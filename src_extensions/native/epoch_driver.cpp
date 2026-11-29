#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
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
  double warm;
  double hot;
  double hysteresis;
  Clk_t max_wait;
  Mesh temperatures{};
  std::array<int, nodes> bands{};
  size_t generation = 0;
  std::unordered_map<ControllerBase*, ThermalRefresh*> refresh_managers;

  void update(const double* mesh) {
    for (int i = 0; i < nodes; ++i) {
      if (!std::isfinite(mesh[i])) throw std::invalid_argument("non-finite temperature");
      temperatures[i] = mesh[i];
      const bool hot_band = mesh[i] >= hot - (bands[i] == 2 ? hysteresis : 0);
      const bool warm_band = mesh[i] >= warm - (bands[i] >= 1 ? hysteresis : 0);
      bands[i] = hot_band ? 2 : warm_band ? 1 : 0;
    }
    ++generation;
  }
};

struct Layout {
  bool hbm4;
  bool folded;
  explicit Layout(const ControllerBase& ctrl, bool folded)
      : hbm4(ctrl.m_device.m_spec->standard_name == "HBM4"), folded(folded) {}

  int node(const AddrVec_t& addr) const {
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

    int coolest = state->bands[layout->node(best->addr_vec)];
    if (!coolest) return best;
    const bool row_hit = best->command == best->final_command;
    for (auto candidate = buffer.begin(); candidate != buffer.end(); ++candidate) {
      if (candidate->type_id < 0 || (candidate->command == candidate->final_command) != row_hit ||
          (filter && !filter(*candidate))) continue;
      const int band = state->bands[layout->node(candidate->addr_vec)];
      if ((band < coolest || (band == coolest && candidate->arrive < best->arrive)) &&
          ctrl->check_timing(candidate->command, candidate->addr_vec)) {
        best = candidate;
        coolest = band;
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
  std::unique_ptr<Layout> layout;
  ThermalRefresh* refresh_manager{};
  bool track_bank_activity;

  void accrue(int pc, Clk_t tick) {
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
    for (auto* bank : ctrl->m_device.m_bank_nodes) {
      auto addr = address_of(bank, spec.level_count);
      const int pc = addr[1];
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
    }
    signals.resize(spec.command_count, -1);
    const std::map<std::string, Signal> kinds{
        {"ACT", Act}, {"PREpb", Pre}, {"PREab", Pre}, {"RD", Read}, {"RDA", Read},
        {"WR", Write}, {"WRA", Write}, {"REFab", Refresh}};
    for (int i = 0; i < spec.command_count; ++i) {
      const auto it = kinds.find(spec.command_names[i]);
      if (it != kinds.end()) signals[i] = it->second;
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

    // The primary matrix uses open-page RD/WR. Auto-precharge events use
    // issue-time spatial attribution when enabled for validation.
    const auto& name = ctrl->m_device.m_spec->command_names[req.command];
    if (signal != Pre && signal != Refresh && name != "RDA" && name != "WRA") return;
    const auto target = ctrl->m_device.get_target_banks(req.command, req.addr_vec);
    if (target.empty()) return;
    for (int id : target) {
      auto& bank = banks[id];
      if (signal == Refresh) {
        for (int node = 0; node < nodes; ++node) {
          weights[bank.pc][Refresh][node] += bank_coverage[id][node] / target.size();
        }
      }
      if (bank.active_node >= 0) {
        accrue(bank.pc, ctrl->m_clk);
        if (signal == Pre || name == "RDA" || name == "WRA")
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
  struct InFlight {
    unsigned readers = 0;
    bool writer = false;
  };
  struct WriteCompletion {
    Clk_t done;
    Clk_t arrival;
    Addr_t address;
  };

  ThermalState state;
  std::vector<EpochTelemetry*> channels;
  std::unique_ptr<IFrontEnd> frontend;
  std::unique_ptr<IMemorySystem> memory;
  std::vector<TraceEntry> trace;
  std::unordered_map<Addr_t, InFlight> in_flight;
  std::deque<WriteCompletion> writes;
  std::map<Clk_t, uint64_t> latencies;
  Clk_t clock = 0;
  Clk_t interval;
  Clk_t write_latency = 0;
  uint64_t accepted = 0;
  uint64_t read_done = 0;
  uint64_t write_done = 0;
  bool repeat;
  bool record_latency;

  void load_trace(const char* path, uint64_t limit) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error(std::string("cannot open trace: ") + path);
    std::string line;
    size_t line_no = 0;
    const auto& spec = *channels.front()->ctrl->m_device.m_spec;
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
        const int size = level ? spec.get_level_size(spec.level_names[level]) : channels.size();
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

  void complete(Addr_t address, bool write, Clk_t arrival) {
    auto it = in_flight.find(address);
    if (write) {
      it->second.writer = false;
      ++write_done;
    } else {
      --it->second.readers;
      ++read_done;
    }
    if (!it->second.writer && !it->second.readers) in_flight.erase(it);
    if (record_latency) ++latencies[clock - arrival];
  }

  void offer_request() {
    if (!repeat && accepted == trace.size()) return;
    const Clk_t arrival = static_cast<Clk_t>(accepted) * interval;
    if (arrival > clock) return;
    const auto& entry = trace[accepted % trace.size()];
    const bool write = entry.type == Request::Type::Write;
    auto existing = in_flight.find(entry.key);
    // Serialize dependencies at the same address through data completion.
    if (existing != in_flight.end() && (write || existing->second.writer)) return;
    Request req(AddrVec_t(entry.addr.begin(), entry.addr.end()), entry.type);
    req.addr = entry.key;
    req.size_bytes = memory->get_tx_bytes();
    req.callback = [this, write, arrival](Request& completed) {
      if (write) {
        writes.push_back({clock + write_latency, arrival, completed.addr});
      } else {
        complete(completed.addr, false, arrival);
      }
    };
    if (!memory->send(req)) return;
    auto& flight = in_flight[entry.key];
    if (write) flight.writer = true;
    else ++flight.readers;
    ++accepted;
  }

 public:
  EpochDriver(const char* config, const char* path, bool repeat, Clk_t interval, uint64_t limit)
      : interval(interval), repeat(repeat) {
    const auto root = Config::parse_config_string(config);
    record_latency = root["record_latency"].as(true);
    state = {
        root["folded"].as(false),
        root["warm"].as(70.0),
        root["hot"].as(80.0),
        root["hysteresis"].as(0.5),
        root["max_wait"].as<Clk_t>(512),
    };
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
    write_latency = spec.get_timing_value("nCWL") + spec.get_timing_value("nBL");
    load_trace(path, limit);
  }

  ~EpochDriver() {
    memory->finalize();
  }

  void temperatures(const double* mesh) { state.update(mesh); }
  bool done() const { return !repeat && accepted == trace.size() && in_flight.empty(); }

  std::string advance(Clk_t ticks) {
    const auto start = clock;
    while (clock - start < ticks && !done()) {
      offer_request();
      ++clock;
      memory->tick();
      while (!writes.empty() && writes.front().done <= clock) {
        const auto write = writes.front();
        writes.pop_front();
        complete(write.address, true, write.arrival);
      }
    }
    memory->update_stats_recursive();
    std::ostringstream out;
    out << std::setprecision(17) << "{\"tick\":" << clock << ",\"tx_bytes\":" << memory->get_tx_bytes()
        << ",\"trace_requests\":" << trace.size() << ",\"done\":" << (done() ? "true" : "false")
        << ",\"accepted\":" << accepted << ",\"reads\":" << read_done
        << ",\"writes\":" << write_done << ",\"outstanding\":" << accepted - read_done - write_done
        << ",\"stats\":";
    json(out, memory->collect_stats());
    out << ",\"latencies\":";
    json_array(out, latencies, [&](const auto& item) { out << '[' << item.first << ',' << item.second << ']'; });
    latencies.clear();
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
