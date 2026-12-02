#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "ramulator/base/config.h"
#include "ramulator/base/factory.h"
#include "ramulator/controller/controller_base.h"
#include "ramulator/controller/plugin/i_controller_plugin.h"
#include "ramulator/controller/refresh/i_refresh_manager.h"
#include "ramulator/frontend/i_frontend.h"
#include "ramulator/memory_system/i_memory_system.h"

namespace {
using namespace Ramulator;
constexpr int layers = 8;
constexpr int regions = 4;
constexpr int nodes = layers * regions;
enum Signal { Act, Pre, Read, Write, Refresh, Active, Idle, SignalCount };
using Mesh = std::array<double, nodes>;
using Weights = std::array<Mesh, SignalCount>;

class ThermalRefresh;

struct ThermalState {
  bool folded;
  bool tpamap;
  bool throttle;
  double warm;
  double hot;
  double hysteresis;
  Clk_t max_wait;
  Mesh temperatures{};
  std::array<int, nodes> bands{};
  std::array<int, nodes> remap_table{};
  double peak_temp = 0.0;
  size_t generation = 0;
  std::unordered_map<ControllerBase*, ThermalRefresh*> refresh_managers;

  void update(const double* mesh) {
    peak_temp = mesh[0];
    for (int i = 0; i < nodes; ++i) {
      if (!std::isfinite(mesh[i])) throw std::invalid_argument("non-finite temperature");
      temperatures[i] = mesh[i];
      peak_temp = std::max(peak_temp, mesh[i]);
      const bool hot_band = mesh[i] >= hot - (bands[i] == 2 ? hysteresis : 0);
      const bool warm_band = mesh[i] >= warm - (bands[i] >= 1 ? hysteresis : 0);
      bands[i] = hot_band ? 2 : warm_band ? 1 : 0;
    }
    if (tpamap) {
      update_tpamap();
    } else {
      for (int i = 0; i < nodes; ++i) remap_table[i] = i;
    }
    ++generation;
  }

  void update_tpamap() {
    // Rank all 32 physical nodes from coolest to hottest (tie-break: higher layer = closer to heatsink).
    std::array<int, nodes> order{};
    for (int i = 0; i < nodes; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (std::abs(temperatures[a] - temperatures[b]) > 1e-6)
        return temperatures[a] < temperatures[b];
      return (a / regions) > (b / regions);  // Prefer upper layers closer to heatsink
    });

    // Clear remaps that have cooled below (warm - hysteresis), keep others if still beneficial.
    std::array<bool, nodes> dst_used{};
    for (int src = 0; src < nodes; ++src) {
      int dst = remap_table[src];
      if (dst != src) {
        if (temperatures[src] < warm - hysteresis || temperatures[dst] >= temperatures[src] - 0.5) {
          remap_table[src] = src;
        } else {
          dst_used[dst] = true;
        }
      }
    }

    // Greedily map hottest unmapped nodes (>= warm) to coolest available nodes.
    size_t cool_idx = 0;
    for (int r = nodes - 1; r >= 0; --r) {
      int src = order[r];
      if (temperatures[src] < warm) break;
      if (remap_table[src] != src) continue;
      while (cool_idx < nodes && (dst_used[order[cool_idx]] || order[cool_idx] == src)) {
        ++cool_idx;
      }
      if (cool_idx >= nodes) break;
      int dst = order[cool_idx];
      if (temperatures[src] - temperatures[dst] >= 0.5) {
        remap_table[src] = dst;
        dst_used[dst] = true;
        ++cool_idx;
      }
    }
  }
};

struct Layout {
  bool hbm4;
  bool folded;
  explicit Layout(const ControllerBase& ctrl, bool folded)
      : hbm4(ctrl.m_device.m_spec->standard_name == "HBM4"), folded(folded) {}

  inline int node(const AddrVec_t& addr) const {
    const int group = addr[3];
    const int bank = addr[4];
    const int quadrant = hbm4 ? group * 2 + bank / 4 : group;
    const int layer = folded ? (addr[2] * 4 + group * 8 + bank + addr[5] / 2048) % layers
                             : (addr[2] * 4 + quadrant) % layers;
    return layer * regions + quadrant;
  }
};

class EpochTelemetry;
thread_local ThermalState* building_state = nullptr;
thread_local std::vector<EpochTelemetry*>* building_channels = nullptr;

AddrVec_t address_of(const DRAMNode* node, int levels) {
  AddrVec_t address(levels, -1);
  for (auto* parent = node; parent; parent = parent->m_parent_node) {
    address[parent->m_level] = parent->m_node_id;
  }
  return address;
}

class ThermalScheduler : public IScheduler, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IScheduler, ThermalScheduler, "ThermalFRFCFS")
  ControllerBase* ctrl{};
  ThermalState* state{};
  IScheduler* baseline{};
  std::unique_ptr<Layout> layout;

  void init() override {
    ctrl = cast_parent<ControllerBase>();
    state = building_state;
    layout = std::make_unique<Layout>(*ctrl, state->folded);
    ConfigNode child(ConfigNode::Map{{"scheduler", ConfigNode::Map{{"impl", "FRFCFS"}}}});
    // The built-in scheduler needs the controller as its parent.
    auto* impl = Factory::create_implementation("scheduler", "FRFCFS", child, ctrl);
    add_child(impl);
    baseline = dynamic_cast<IScheduler*>(impl);
  }

  ReqBuffer::iterator get_best_request(ReqBuffer& buffer, RequestFilterRef filter) override {
    auto best = baseline->get_best_request(buffer, filter);
    if (best == buffer.end() || best->type_id < 0 ||
        ctrl->m_clk - best->arrive >= state->max_wait ||
        !ctrl->check_timing(best->command, best->addr_vec)) return best;

    const int best_node = layout->node(best->addr_vec);
    int coolest = state->bands[best_node];
    double coolest_temp = state->temperatures[best_node];
    if (!coolest) return best;
    const bool row_hit = best->command == best->final_command;
    for (auto candidate = buffer.begin(); candidate != buffer.end(); ++candidate) {
      if (candidate->type_id < 0 || (candidate->command == candidate->final_command) != row_hit ||
          (filter && !filter(*candidate))) continue;
      const int c_node = layout->node(candidate->addr_vec);
      const int band = state->bands[c_node];
      const double c_temp = state->temperatures[c_node];
      const bool cooler = (band < coolest) ||
                          (band == coolest && c_temp < coolest_temp - 0.25) ||
                          (band == coolest && std::abs(c_temp - coolest_temp) <= 0.25 && candidate->arrive < best->arrive);
      if (cooler && ctrl->check_timing(candidate->command, candidate->addr_vec)) {
        best = candidate;
        coolest = band;
        coolest_temp = c_temp;
      }
    }
    return best;
  }
};

class ThermalRefresh : public IRefreshManager, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IRefreshManager, ThermalRefresh, "ThermalAllBank")

  struct Scope {
    AddrVec_t addr;
    std::vector<int> nodes;
    Clk_t last_due = 0;
    bool due = false;
    bool pending = false;
  };
  ControllerBase* ctrl{};
  ThermalState* state{};
  std::vector<Scope> scopes;
  int refab{};
  Clk_t interval{};
  uint64_t due_count = 0;
  uint64_t enqueued = 0;
  size_t generation = 0;
  std::vector<Clk_t> refresh_intervals;

  void init() override {
    ctrl = cast_parent<ControllerBase>();
    state = building_state;
    state->refresh_managers.emplace(ctrl, this);
    const auto& spec = *ctrl->m_device.m_spec;
    const Layout layout(*ctrl, state->folded);
    refab = spec.get_command_id("REFab");
    interval = spec.get_timing_value("nREFI");
    ctrl->m_device.m_root->for_each_at_level(spec.get_level_id("PseudoChannel"), [&](DRAMNode* pc) {
      Scope scope{.addr = address_of(pc, spec.level_count), .nodes = {}};
      pc->for_each_at_level(spec.get_level_id("Bank"), [&](DRAMNode* bank) {
        auto addr = address_of(bank, spec.level_count);
        for (int fold = 0; fold < (state->folded ? layers : 1); ++fold) {
          addr[5] = fold * 2048;
          scope.nodes.push_back(layout.node(addr));
        }
      });
      std::sort(scope.nodes.begin(), scope.nodes.end());
      scope.nodes.erase(std::unique(scope.nodes.begin(), scope.nodes.end()), scope.nodes.end());
      scopes.push_back(std::move(scope));
    });
    refresh_intervals.assign(scopes.size(), interval);
    m_stats.add("refresh_due", due_count);
    m_stats.add("refresh_enqueued", enqueued);
    m_stats.add("refresh_intervals_ticks", refresh_intervals);
  }

  void tick() override {
    if (generation != state->generation) {
      generation = state->generation;
      for (size_t pc = 0; pc < scopes.size(); ++pc) {
        int band = 0;
        for (int node : scopes[pc].nodes) band = std::max(band, state->bands[node]);
        refresh_intervals[pc] = interval / (1 << band);
      }
    }
    for (size_t pc = 0; pc < scopes.size(); ++pc) {
      auto& scope = scopes[pc];
      if (scope.pending) continue;
      if (!scope.due && ctrl->m_clk - scope.last_due >= refresh_intervals[pc]) {
        scope.due = true;
        ++due_count;
      }
      if (!scope.due) continue;
      Request req(scope.addr, Request::Cmd, refab);
      req.addr_vec[0] = ctrl->m_channel_id;
      if (ctrl->priority_send(req)) {
        scope.last_due = ctrl->m_clk;
        scope.due = false;
        scope.pending = true;
        ++enqueued;
      }
    }
  }

 public:
  void issued(const AddrVec_t& addr) {
    for (auto& scope : scopes) {
      if (scope.addr[1] == addr[1]) scope.pending = false;
    }
  }
};

class EpochTelemetry : public IControllerPlugin, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IControllerPlugin, EpochTelemetry, "EpochTelemetry")

  struct Bank {
    int pc;
    int active_node = -1;
  };
  std::vector<Bank> banks;
  std::vector<Mesh> bank_coverage;
  std::vector<Mesh> coverage;
  std::vector<Mesh> open;
  std::vector<Clk_t> last_change;
  std::vector<int> signals;
  std::vector<uint8_t> pre_or_auto;
  std::vector<uint8_t> single_bank_cmd;
  std::vector<std::vector<int>> pc_banks;
  std::vector<int> all_banks;
  std::unique_ptr<Layout> layout;
  ThermalRefresh* refresh_manager{};
  bool track_bank_activity;

  inline void accrue(int pc, Clk_t tick) {
    const Clk_t elapsed = tick - last_change[pc];
    if (!elapsed) return;
    for (int i = 0; i < nodes; ++i) weights[pc][Active][i] += elapsed * open[pc][i];
    last_change[pc] = tick;
  }

  void init() override {
    ctrl = cast_parent<ControllerBase>();
    track_bank_activity = m_config["track_bank_activity"].as(true);
    building_channels->push_back(this);
    const auto refresh = building_state->refresh_managers.find(ctrl);
    if (refresh != building_state->refresh_managers.end()) refresh_manager = refresh->second;
    const auto& spec = *ctrl->m_device.m_spec;
    layout = std::make_unique<Layout>(*ctrl, building_state->folded);
    const int pc_count = spec.get_level_size("PseudoChannel");
    weights.resize(pc_count);
    open.resize(pc_count);
    coverage.resize(pc_count);
    last_change.resize(pc_count);
    pc_banks.resize(pc_count);
    for (auto* bank : ctrl->m_device.m_bank_nodes) {
      auto addr = address_of(bank, spec.level_count);
      const int pc = addr[1];
      const int id = static_cast<int>(banks.size());
      Mesh footprint{};
      const int count = layout->folded ? layers : 1;
      for (int fold = 0; fold < count; ++fold) {
        addr[5] = fold * 2048;
        const int node = layout->node(addr);
        footprint[node] += 1.0 / count;
        coverage[pc][node] += 1.0 / count;
      }
      bank_coverage.push_back(footprint);
      banks.push_back({pc});
      pc_banks[pc].push_back(id);
      all_banks.push_back(id);
    }
    signals.resize(spec.command_count, -1);
    pre_or_auto.resize(spec.command_count, 0);
    single_bank_cmd.resize(spec.command_count, 0);
    const std::map<std::string, Signal> kinds{
        {"ACT", Act}, {"PREpb", Pre}, {"PREab", Pre}, {"RD", Read}, {"RDA", Read},
        {"WR", Write}, {"WRA", Write}, {"REFab", Refresh}};
    for (int i = 0; i < spec.command_count; ++i) {
      const auto& cmd_name = spec.command_names[i];
      const auto it = kinds.find(cmd_name);
      if (it != kinds.end()) signals[i] = it->second;
      if (cmd_name == "PREpb" || cmd_name == "RDA" || cmd_name == "WRA") {
        pre_or_auto[i] = 1;
        single_bank_cmd[i] = 1;
      } else if (cmd_name == "PREab") {
        pre_or_auto[i] = 1;
      }
    }
    counts.resize(spec.command_count);
  }

  void on_issue(const Request& req) override {
    ++counts[req.command];
    const int signal = signals[req.command];
    if (signal < 0) return;
    if (signal == Refresh && refresh_manager) refresh_manager->issued(req.addr_vec);
    const int pc = req.addr_vec[1];
    if (signal == Act || signal == Read || signal == Write) {
      const int node = layout->node(req.addr_vec);
      weights[pc][signal][node] += 1;
      if (signal == Act && track_bank_activity) {
        const int id = ctrl->m_device.get_flat_bank_id(req.addr_vec);
        accrue(pc, ctrl->m_clk);
        if (banks[id].active_node >= 0) --open[pc][banks[id].active_node];
        banks[id].active_node = node;
        ++open[pc][node];
      }
    }
    if (!track_bank_activity && signal != Refresh) return;

    const bool auto_or_pre = pre_or_auto[req.command] != 0;
    if (!auto_or_pre && signal != Refresh) return;

    if (single_bank_cmd[req.command]) {
      const int id = ctrl->m_device.get_flat_bank_id(req.addr_vec);
      auto& bank = banks[id];
      if (bank.active_node >= 0) {
        accrue(bank.pc, ctrl->m_clk);
        weights[bank.pc][Pre][bank.active_node] += 1;
        --open[bank.pc][bank.active_node];
        bank.active_node = -1;
      }
      return;
    }

    // Channel/PC-wide command (PREab or REFab)
    const auto& target = (pc >= 0 && static_cast<size_t>(pc) < pc_banks.size()) ? pc_banks[pc] : all_banks;
    if (target.empty()) return;
    const double inv_target = 1.0 / static_cast<double>(target.size());
    for (int id : target) {
      auto& bank = banks[id];
      if (signal == Refresh) {
        for (int node = 0; node < nodes; ++node) {
          weights[bank.pc][Refresh][node] += bank_coverage[id][node] * inv_target;
        }
      }
      if (bank.active_node >= 0) {
        accrue(bank.pc, ctrl->m_clk);
        if (auto_or_pre)
          weights[bank.pc][Pre][bank.active_node] += 1;
        --open[bank.pc][bank.active_node];
        bank.active_node = -1;
      }
    }
  }

 public:
  ControllerBase* ctrl{};
  std::vector<Weights> weights;
  std::vector<uint64_t> counts;

  void finish_window(Clk_t elapsed) {
    for (size_t pc = 0; pc < weights.size(); ++pc) {
      if (track_bank_activity) accrue(pc, ctrl->m_clk);
      for (int node = 0; node < nodes; ++node) {
        weights[pc][Idle][node] = elapsed * coverage[pc][node];
      }
    }
  }

  void reset_window() {
    for (auto& weight : weights) weight = {};
    std::fill(counts.begin(), counts.end(), 0);
  }
};

// Flat open-addressing hash table for in-flight address dependency tracking.
class InFlightTable {
  struct Slot {
    Addr_t key = 0;
    unsigned readers = 0;
    bool writer = false;
    bool occupied = false;
  };
  std::vector<Slot> slots;
  size_t count = 0;

  static inline size_t hash_key(Addr_t k) {
    uint64_t x = static_cast<uint64_t>(k);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<size_t>(x);
  }

  void rehash(size_t new_cap) {
    std::vector<Slot> old = std::move(slots);
    slots.assign(new_cap, Slot{});
    const size_t mask = new_cap - 1;
    for (const auto& s : old) {
      if (!s.occupied) continue;
      size_t idx = hash_key(s.key) & mask;
      while (slots[idx].occupied) idx = (idx + 1) & mask;
      slots[idx] = s;
    }
  }

 public:
  InFlightTable() : slots(1024) {}

  bool empty() const { return count == 0; }

  bool is_blocked(Addr_t key, bool write) const {
    const size_t mask = slots.size() - 1;
    size_t idx = hash_key(key) & mask;
    while (slots[idx].occupied) {
      if (slots[idx].key == key) {
        return write || slots[idx].writer;
      }
      idx = (idx + 1) & mask;
    }
    return false;
  }

  void insert(Addr_t key, bool write) {
    if ((count + 1) * 2 >= slots.size()) rehash(slots.size() * 2);
    const size_t mask = slots.size() - 1;
    size_t idx = hash_key(key) & mask;
    while (slots[idx].occupied) {
      if (slots[idx].key == key) {
        if (write) slots[idx].writer = true;
        else ++slots[idx].readers;
        return;
      }
      idx = (idx + 1) & mask;
    }
    slots[idx].key = key;
    slots[idx].writer = write;
    slots[idx].readers = write ? 0 : 1;
    slots[idx].occupied = true;
    ++count;
  }

  void complete(Addr_t key, bool write) {
    const size_t mask = slots.size() - 1;
    size_t idx = hash_key(key) & mask;
    while (slots[idx].occupied) {
      if (slots[idx].key == key) {
        if (write) slots[idx].writer = false;
        else --slots[idx].readers;
        if (!slots[idx].writer && !slots[idx].readers) {
          // Backward-shift deletion to keep probe chains tight without tombstones.
          --count;
          size_t empty_idx = idx;
          size_t curr = (idx + 1) & mask;
          while (slots[curr].occupied) {
            size_t home = hash_key(slots[curr].key) & mask;
            if (((curr - home) & mask) >= ((curr - empty_idx) & mask)) {
              slots[empty_idx] = slots[curr];
              empty_idx = curr;
            }
            curr = (curr + 1) & mask;
          }
          slots[empty_idx].occupied = false;
        }
        return;
      }
      idx = (idx + 1) & mask;
    }
  }
};

void json(std::ostream& out, const ConfigNode& node) {
  if (node.is_map()) {
    out << '{';
    bool first = true;
    for (const auto& [key, value] : node.map()) {
      if (!first) out << ',';
      first = false;
      out << std::quoted(key) << ':';
      json(out, value);
    }
    out << '}';
  } else if (node.is_sequence()) {
    out << '[';
    bool first = true;
    for (const auto& value : node.seq()) {
      if (!first) out << ',';
      first = false;
      json(out, value);
    }
    out << ']';
  } else if (node.is_scalar()) {
    out << std::quoted(node.scalar());
  } else {
    out << "null";
  }
}

template <class Range, class Emit>
void json_array(std::ostream& out, const Range& items, Emit emit) {
  out << '[';
  bool first = true;
  for (const auto& value : items) {
    if (!first) out << ',';
    first = false;
    emit(value);
  }
  out << ']';
}

class EpochDriver {
  struct TraceEntry {
    int type;
    std::array<int, 7> addr;
    Addr_t key;
  };
  struct WriteCompletion {
    Clk_t done;
    Clk_t arrival;
    Addr_t address;
  };

  static constexpr Clk_t FAST_LATENCY_BUCKETS = 8192;

  ThermalState state;
  std::vector<EpochTelemetry*> channels;
  std::unique_ptr<IFrontEnd> frontend;
  std::unique_ptr<IMemorySystem> memory;
  std::vector<TraceEntry> trace;
  InFlightTable in_flight;
  std::vector<WriteCompletion> writes_ring;
  size_t writes_head = 0;
  size_t writes_size = 0;
  std::vector<uint64_t> fast_latencies;
  std::unordered_map<Clk_t, uint64_t> slow_latencies;
  Clk_t clock = 0;
  Clk_t interval;
  Clk_t write_latency = 0;
  uint64_t accepted = 0;
  uint64_t read_done = 0;
  uint64_t write_done = 0;
  uint64_t remapped_epoch = 0;
  bool repeat;
  bool record_latency;
  bool hbm4_mode = true;
  bool has_pending = false;
  bool dep_blocked = false;
  bool pending_remapped = false;
  Request pending_req{AddrVec_t(7, 0), Request::Type::Read};
  Addr_t pending_key = 0;
  bool pending_write = false;
  Clk_t pending_arrival = 0;

  inline void push_write(WriteCompletion wc) {
    if (writes_size == writes_ring.size()) {
      size_t new_cap = writes_ring.empty() ? 256 : writes_ring.size() * 2;
      std::vector<WriteCompletion> next(new_cap);
      for (size_t i = 0; i < writes_size; ++i) {
        next[i] = writes_ring[(writes_head + i) % writes_ring.size()];
      }
      writes_ring = std::move(next);
      writes_head = 0;
    }
    writes_ring[(writes_head + writes_size) % writes_ring.size()] = wc;
    ++writes_size;
  }

  void load_trace(const char* path, uint64_t limit) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error(std::string("cannot open trace: ") + path);
    std::string line;
    size_t line_no = 0;
    const auto& spec = *channels.front()->ctrl->m_device.m_spec;
    std::array<int, 7> level_sizes{};
    for (size_t level = 0; level < 7; ++level) {
      level_sizes[level] = level ? spec.get_level_size(spec.level_names[level]) : static_cast<int>(channels.size());
    }
    while ((!limit || trace.size() < limit) && std::getline(input, line)) {
      ++line_no;
      if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
      std::istringstream parser(line);
      std::string op;
      TraceEntry entry{};
      parser >> op;
      if (op != "R" && op != "W") throw std::runtime_error("invalid trace operation at line " + std::to_string(line_no));
      entry.type = op == "R" ? Request::Type::Read : Request::Type::Write;
      for (size_t level = 0; level < entry.addr.size(); ++level) {
        char separator;
        if (level && (!(parser >> separator) || separator != ','))
          throw std::runtime_error("expected comma at trace line " + std::to_string(line_no));
        const int size = level_sizes[level];
        if (!(parser >> entry.addr[level]) || entry.addr[level] < 0 || entry.addr[level] >= size)
          throw std::runtime_error("address outside DRAM geometry at trace line " + std::to_string(line_no));
        entry.key = entry.key * size + entry.addr[level];
      }
      std::string extra;
      if (parser >> extra) throw std::runtime_error("extra trace data at line " + std::to_string(line_no));
      trace.push_back(entry);
    }
    if (trace.empty()) throw std::runtime_error("trace has no requests");
  }

  inline void complete(Addr_t address, bool write, Clk_t arrival) {
    in_flight.complete(address, write);
    dep_blocked = false;
    if (write) ++write_done;
    else ++read_done;
    if (record_latency) {
      const Clk_t lat = clock - arrival;
      if (lat >= 0 && lat < FAST_LATENCY_BUCKETS) ++fast_latencies[lat];
      else ++slow_latencies[lat];
    }
  }

  inline void offer_request() {
    if (state.throttle && state.peak_temp >= state.hot) {
      // Proportional duty-cycle pacing above hot threshold to cap peak Tj while preserving high BW.
      const uint64_t mask = (state.peak_temp >= state.hot + 2.0) ? 3ULL : 7ULL;
      if ((static_cast<uint64_t>(clock) & mask) == 0ULL) return;
    }
    if (!has_pending) {
      if (!repeat && accepted == trace.size()) return;
      const Clk_t arrival = static_cast<Clk_t>(accepted) * interval;
      if (arrival > clock) return;
      if (dep_blocked) return;
      const auto& entry = trace[accepted % trace.size()];
      const bool write = entry.type == Request::Type::Write;
      if (in_flight.is_blocked(entry.key, write)) {
        dep_blocked = true;
        return;
      }
      pending_key = entry.key;
      pending_write = write;
      pending_arrival = arrival;
      pending_req.type_id = entry.type;
      for (size_t i = 0; i < 7; ++i) pending_req.addr_vec[i] = entry.addr[i];
      pending_remapped = false;

      if (state.tpamap) {
        const int sid = entry.addr[2];
        const int bg = entry.addr[3];
        const int bk = entry.addr[4];
        const int row = entry.addr[5];
        const int quad = hbm4_mode ? (bg * 2 + bk / 4) : bg;
        const int layer = state.folded ? ((sid * 4 + bg * 8 + bk + row / 2048) % layers)
                                       : ((sid * 4 + quad) % layers);
        const int src_node = layer * regions + quad;
        const int dst_node = state.remap_table[src_node];
        if (dst_node != src_node) {
          const int dst_layer = dst_node / regions;
          const int dst_quad = dst_node % regions;
          if (hbm4_mode) {
            const int dst_bg = dst_quad / 2;
            if (!state.folded) {
              pending_req.addr_vec[2] = dst_layer / 4;
              pending_req.addr_vec[3] = dst_bg;
              pending_req.addr_vec[4] = (dst_quad % 2) * 4 + (bk % 4);
            } else {
              const int sub = row / 2048;
              const int base_bk = (dst_quad % 2) * 4;
              const int target_mod = ((dst_layer - sub) % layers + layers) % layers;
              const int dst_bk = base_bk + ((target_mod - base_bk) & 3);
              const int dst_sid = (((dst_bk + sub) & 7) == dst_layer) ? 0 : 1;
              pending_req.addr_vec[2] = dst_sid;
              pending_req.addr_vec[3] = dst_bg;
              pending_req.addr_vec[4] = dst_bk;
            }
          } else {
            pending_req.addr_vec[2] = dst_layer / 4;
            pending_req.addr_vec[3] = dst_quad;
          }
          pending_remapped = true;
        }
      }

      pending_req.addr = entry.key;
      pending_req.size_bytes = memory->get_tx_bytes();
      pending_req.callback = [this, write, arrival](Request& completed) {
        if (write) {
          push_write({clock + write_latency, arrival, completed.addr});
        } else {
          complete(completed.addr, false, arrival);
        }
      };
      has_pending = true;
    }
    if (!memory->send(pending_req)) return;
    has_pending = false;
    if (pending_remapped) ++remapped_epoch;
    in_flight.insert(pending_key, pending_write);
    ++accepted;
  }

 public:
  EpochDriver(const char* config, const char* path, bool repeat, Clk_t interval, uint64_t limit)
      : interval(interval), repeat(repeat) {
    const auto root = Config::parse_config_string(config);
    record_latency = root["record_latency"].as(true);
    if (record_latency) fast_latencies.assign(FAST_LATENCY_BUCKETS, 0);
    writes_ring.resize(256);
    state = {
        root["folded"].as(false),
        root["tpamap"].as(false),
        root["throttle"].as(false),
        root["warm"].as(70.0),
        root["hot"].as(80.0),
        root["hysteresis"].as(0.5),
        root["max_wait"].as<Clk_t>(512),
    };
    for (int i = 0; i < nodes; ++i) state.remap_table[i] = i;
    if (interval < 1 || state.max_wait < 1 || state.hot <= state.warm ||
        state.hysteresis < 0 || state.hysteresis >= state.hot - state.warm) {
      throw std::invalid_argument("invalid offered interval or thermal policy settings");
    }
    building_state = &state;
    building_channels = &channels;
    try {
      frontend.reset(Factory::create_frontend(root));
      memory.reset(Factory::create_memory_system(root));
    } catch (...) {
      building_state = nullptr;
      building_channels = nullptr;
      throw;
    }
    building_state = nullptr;
    building_channels = nullptr;
    frontend->connect_memory_system(memory.get());
    memory->connect_frontend(frontend.get());
    if (channels.empty()) throw std::runtime_error("Ramulator has no telemetry channels");
    const auto& spec = *channels.front()->ctrl->m_device.m_spec;
    hbm4_mode = (spec.standard_name == "HBM4");
    write_latency = spec.get_timing_value("nCWL") + spec.get_timing_value("nBL");
    load_trace(path, limit);
  }

  ~EpochDriver() {
    memory->finalize();
  }

  void temperatures(const double* mesh) {
    state.update(mesh);
    if (state.tpamap) has_pending = false;
  }
  inline bool done() const { return !repeat && accepted == trace.size() && in_flight.empty(); }

  std::string advance(Clk_t ticks) {
    const auto start = clock;
    while (clock - start < ticks && !done()) {
      offer_request();
      ++clock;
      memory->tick();
      while (writes_size > 0 && writes_ring[writes_head].done <= clock) {
        const auto write = writes_ring[writes_head];
        writes_head = (writes_head + 1) % writes_ring.size();
        --writes_size;
        complete(write.address, true, write.arrival);
      }
    }
    memory->update_stats_recursive();
    std::ostringstream out;
    out << std::setprecision(17) << "{\"tick\":" << clock << ",\"tx_bytes\":" << memory->get_tx_bytes()
        << ",\"trace_requests\":" << trace.size() << ",\"done\":" << (done() ? "true" : "false")
        << ",\"accepted\":" << accepted << ",\"reads\":" << read_done
        << ",\"writes\":" << write_done << ",\"outstanding\":" << accepted - read_done - write_done
        << ",\"remapped_accesses\":" << remapped_epoch
        << ",\"stats\":";
    remapped_epoch = 0;
    json(out, memory->collect_stats());
    out << ",\"channels\":";
    json_array(out, channels, [&](auto* channel) {
      channel->finish_window(clock - start);
      out << "{\"counts\":{";
      bool first = true;
      const auto& spec = *channel->ctrl->m_device.m_spec;
      for (int i = 0; i < spec.command_count; ++i) {
        if (!channel->counts[i]) continue;
        if (!first) out << ',';
        first = false;
        out << std::quoted(spec.command_names[i]) << ':' << channel->counts[i];
      }
      out << "},\"weights\":";
      json_array(out, channel->weights, [&](const auto& domain) {
        json_array(out, domain, [&](const auto& mesh) {
          json_array(out, mesh, [&](double weight) { out << weight; });
        });
      });
      out << '}';
      channel->reset_window();
    });
    out << '}';
    return out.str();
  }

  std::string latency_summary_json() const {
    if (!record_latency) return "{\"count\":0,\"p50_ticks\":null,\"p95_ticks\":null}";
    uint64_t total = 0;
    for (Clk_t lat = 0; lat < FAST_LATENCY_BUCKETS; ++lat) {
      total += fast_latencies[lat];
    }
    for (const auto& [lat, cnt] : slow_latencies) {
      total += cnt;
    }
    if (total == 0) return "{\"count\":0,\"p50_ticks\":null,\"p95_ticks\":null}";

    auto find_quantile = [&](int pct) -> Clk_t {
      uint64_t rank = (total * static_cast<uint64_t>(pct) + 99) / 100;
      if (rank < 1) rank = 1;
      for (Clk_t lat = 0; lat < FAST_LATENCY_BUCKETS; ++lat) {
        if (fast_latencies[lat] >= rank) return lat;
        rank -= fast_latencies[lat];
      }
      std::vector<std::pair<Clk_t, uint64_t>> tail(slow_latencies.begin(), slow_latencies.end());
      std::sort(tail.begin(), tail.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      for (const auto& [lat, cnt] : tail) {
        if (cnt >= rank) return lat;
        rank -= cnt;
      }
      return 0;
    };

    const Clk_t p50 = find_quantile(50);
    const Clk_t p95 = find_quantile(95);
    std::ostringstream out;
    out << "{\"count\":" << total << ",\"p50_ticks\":" << p50 << ",\"p95_ticks\":" << p95 << "}";
    return out.str();
  }
};

thread_local std::string result;
thread_local std::string error;
}  // namespace

extern "C" {
const char* hbm_error() { return error.c_str(); }

EpochDriver* hbm_create(const char* config, const char* trace, bool repeat, int64_t interval, uint64_t limit) {
  try {
    return new EpochDriver(config, trace, repeat, interval, limit);
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}

const char* hbm_advance(EpochDriver* driver, int64_t ticks) {
  try {
    result = driver->advance(ticks);
    return result.c_str();
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}

const char* hbm_latency_summary(EpochDriver* driver) {
  try {
    result = driver->latency_summary_json();
    return result.c_str();
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}

bool hbm_temperatures(EpochDriver* driver, const double* temperatures) {
  try {
    driver->temperatures(temperatures);
    return true;
  } catch (const std::exception& e) {
    error = e.what();
    return false;
  }
}

void hbm_destroy(EpochDriver* driver) { delete driver; }
}
