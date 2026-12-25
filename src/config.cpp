#include "biobrain/config.hpp"
#include "biobrain/memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace bio {

namespace {

uint64_t parse_u64(const std::string& s, const std::string& name) {
    if (s.empty()) throw std::runtime_error("missing value for " + name);
    char* end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') {
        throw std::runtime_error("invalid integer for " + name + ": " + s);
    }
    return uint64_t(v);
}

double parse_double(const std::string& s, const std::string& name) {
    if (s.empty()) throw std::runtime_error("missing value for " + name);
    char* end = nullptr;
    errno = 0;
    double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == s.c_str() || *end != '\0') {
        throw std::runtime_error("invalid number for " + name + ": " + s);
    }
    return v;
}

}

bool is_tiered(const Config& cfg) {
    if (cfg.mode == RunMode::Tiered) return true;
    if (cfg.mode == RunMode::Explicit) return false;
    return cfg.neurons > 2000000ull;
}

uint64_t usable_vram_bytes(const Config& cfg) {
    uint64_t vram = uint64_t(std::llround(cfg.vram_gb * double(kGiB)));
    uint64_t reserve = vram / 20ull;
    if (vram >= 16ull * kGiB) reserve = std::max<uint64_t>(4ull * kGiB, reserve);
    return vram > reserve ? vram - reserve : 0ull;
}

std::string usage_text() {
    std::ostringstream o;
    o << "biobrain - biophysical whole-brain embodied organism simulator\n\n"
      << "Usage: biobrain [options]\n"
      << "  --neurons N              neuron count (default 100000000000 = human brain, min 16000)\n"
      << "  --scale X                multiply neuron count (default 100B x X, e.g. 2 = 200B)\n"
      << "  --human                  preset: 1e11 neurons, 80 GB device, human atlas, tiered mode (the default)\n"
      << "  --mode MODE              auto | explicit | tiered (auto picks tiered above 2e6 neurons)\n"
      << "  --gpu NAME               device profile: rtx6000pro (96 GB, 1792 GB/s, 125 TF) | a100 (40 GB, 1555 GB/s, 19.5 TF) | a40 | rtx5060\n"
      << "  --vram-gb GB             device VRAM for the memory plan (default 80; use 96 for RTX PRO 6000, 48 for A40)\n"
      << "  --plan-speed FACTOR      realtime factor the tier planner budgets for (default 2)\n"
      << "  --bw-gbs GBPS            effective device bandwidth override for the speed model\n"
      << "  --tflops TF              effective FP32 throughput override for the speed model\n"
      << "  --hot N                  detailed spiking neurons (tiered mode, default from plan)\n"
      << "  --warm N                 reduced spiking neurons (tiered mode, default from plan)\n"
      << "  --modules M              anatomical modules (tiered mode, default from plan)\n"
      << "  --degree D               module coupling in-degree (default 16)\n"
      << "  --fanout F               warm procedural fan-out (default 64)\n"
      << "  --hot-fanout F           hot procedural fan-out (default 32)\n"
      << "  --hot-block N            detailed neuron block size (default 256, power of two)\n"
      << "  --atlas NAME             cortex (default: 70% of neurons in cerebral cortex, 516T synapses) | human (biological 19% cortex / 80% cerebellum) | legacy\n"
      << "  --mf-dt MS               mean-field population step (default 2)\n"
      << "  --promote-ms MS          detailed-core reallocation interval (default 100)\n"
      << "  --learn-ratio X          learning clock: biological learning seconds per simulated second\n"
      << "                           (default 8766 = 1 year per hour; 1 = biological speed)\n"
      << "  --learn-hour             learn 1 year per simulated hour (default)\n"
      << "  --learn-day              learn 1 year per simulated day\n"
      << "  --learn-years N          learning target: learn N biological years of experience (e.g. 1000000)\n"
      << "  --learn-within-hours H   wall-hour budget for --learn-years (default 3; at 2x GPU speed it finishes twice as fast)\n"
      << "  --learn-max              maximum learning clock (ratio 1e14: millions of learn-years even for tiny CPU runs)\n"
      << "  --learn-slots E          learned spike-timing synapses per detailed neuron (default 8, 0-32)\n"
      << "  --learn-ms MS            plasticity/consolidation interval (default 20)\n"
      << "  --life DAYS              v1: live an embodied 2026 life for DAYS days and report evolution\n"
      << "  --feed DIR               curated real-world feed directory (default data/feed)\n"
      << "  --start-date YYYY-MM-DD  2026 life start date (default 2026-01-01)\n"
      << "  --life-neural-ms MS      brain time per life activity chunk (default 100)\n"
      << "  --life-years N           live a full life from birth to age N (85 typical, 1-120)\n"
      << "  --life-speed D           life speed: simulated life days per wall-clock second (0 = max)\n"
      << "  --life-focus-every N     one full neural day every N life days (default 30, 0 = none)\n"
      << "  --pc DIR                 enable the sandboxed PC (files + safe shell) rooted at DIR\n"
      << "  --pc-desktop             also allow real mouse/keyboard desktop control (Windows/Linux X11)\n"
      << "  --eyes DIR               real-photo eye dataset directory (default data/eyes)\n"
      << "  --see IMAGE.ppm          run the eyes -> LGN -> V1 -> streams -> IT pipeline on an image and print what it sees\n"
      << "  --work ROLE              v2: run a business for us as owner | employee\n"
      << "  --business NAME          bakery | bookshop | tutoring | repair | studio (default bakery)\n"
      << "  --skill TEXT             do one skilled task (code | science | design | web | data | writing | qa) in the pc sandbox\n"
      << "  --skill-kind NAME        force the skill instead of routing from the request\n"
      << "  --computer-use           real desktop: capture the screen into the eyes and run --computer-actions like a user\n"
      << "  --computer-actions LIST  ;-separated: capture | move:X,Y | click | dclick | rclick | scroll:N | key:COMBO | type:TEXT | wait:MS\n"
      << "  --values LIST            life values for the policy engine, e.g. curiosity=0.9,health=0.6,social=0.5,security=0.4,calm=0.4,achievement=0.7\n"
      << "  --mind QUESTION          ask the understanding system (concepts, is-a graph, causes, analogy) and print what it understood\n"
      << "  --say TEXT               talk to the person (one shot): replies from self, feelings, memory and knowledge; saves memory\n"
      << "  --chat                   interactive chat loop (stdin) with persistent memory\n"
      << "  --memory DIR             persistent memory directory (memory.txt: episodes, facts, lexicon, profile, skills); shared by life and chat\n"
      << "  --voice FILE             write the spoken reply audio to FILE (Windows SAPI natural voice, or built-in formant synth fallback)\n"
      << "  --speak                  speak the reply aloud through the system voice\n"
      << "  --room N                 live in the training room for N days: skills, discovery, synthesis, invention, retention, reflection\n"
      << "  --room-dir DIR           room directory for checkpoints, workspace files and persistent memory (default room)\n"
      << "  --discover NAME|FILE.csv find a law: built-in lab phenomenon (pendulum, spring, resistor, projectile, free_fall, area_square) or a CSV dataset\n"
      << "  --invent BRIEF           propose grounded inventions for a brief (e.g. \"solar energy storage\")\n"
      << "  --shift-hours H          continuous awake shift length, 8-10 typical (default 9)\n"
      << "  --tasks FILE             JSONL work requests to complete during the shift\n"
      << "  --output FILE            write completed work requests (JSONL) here\n"
      << "  --ask TEXT               complete a single work request and print the answer\n"
      << "  --brief TEXT             manager/owner instruction for the shift\n"
      << "  --shift-neural-ms MS     brain time per shift work slot (default 100)\n"
      << "  --work-days N            consecutive work days (default 1)\n"
      << "  --synapses CAP           explicit synapse pool capacity (default neurons*500)\n"
      << "  --syn-per-neuron K       initial synapses per neuron (default 350)\n"
      << "  --grid G                 explicit chemical voxel grid edge (default 256)\n"
      << "  --seed N                 deterministic seed\n"
      << "  --scenario NAME          free | stage1 | stage2 | stage3 (explicit mode)\n"
      << "  --duration SEC           simulated seconds before exit (0 = unlimited)\n"
      << "  --speed FACTOR           realtime pacing; 0 or max = unthrottled\n"
      << "  --chem-dt MS             chemistry interval (explicit mode, default 20)\n"
      << "  --viewer                 start HTTP/WebSocket canvas viewer (explicit mode)\n"
      << "  --port P                 viewer port (default 8080)\n"
      << "  --web-root DIR           directory containing index.html (default web)\n"
      << "  --load PATH              load binary checkpoint\n"
      << "  --save PATH              save binary checkpoint on exit\n"
      << "  --checkpoint-every SEC   periodic checkpoint interval\n"
      << "  --report PATH            write JSON run report on exit\n"
      << "  --cuda                   require the CUDA backend (tiered kernels or explicit brain)\n"
      << "  --cpu                    force CPU backend\n"
      << "  --memory-map             print the memory and speed plan and exit\n"
      << "  --quiet                  suppress startup banner\n"
      << "  --ablate-dopamine        ablation: disable dopamine release\n"
      << "  --ablate-acetylcholine   ablation: disable acetylcholine release\n"
      << "  --threads N              worker threads (0 = hardware concurrency)\n"
      << "  --help                   show this help\n";
    return o.str();
}

Config parse_config(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + name);
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            std::cout << usage_text();
            std::exit(0);
        } else if (a == "--human") {
            cfg.neurons = 100000000000ull;
            cfg.vram_gb = 80.0;
            cfg.mode = RunMode::Tiered;
            cfg.human_atlas = true;
        } else if (a == "--neurons") {
            cfg.neurons = parse_u64(need(a), a);
        } else if (a == "--scale") {
            cfg.scale = parse_double(need(a), a);
        } else if (a == "--mode") {
            std::string v = need(a);
            if (v == "auto") cfg.mode = RunMode::Auto;
            else if (v == "explicit") cfg.mode = RunMode::Explicit;
            else if (v == "tiered") cfg.mode = RunMode::Tiered;
            else throw std::runtime_error("unknown --mode: " + v);
        } else if (a == "--gpu") {
            cfg.gpu = need(a);
            if (cfg.gpu == "rtx6000pro" || cfg.gpu == "rtx6000" || cfg.gpu == "colab") {
                cfg.vram_gb = 96.0; cfg.bw_gbs = 1792.0; cfg.tflops = 125.0;
            } else if (cfg.gpu == "a40") {
                cfg.vram_gb = 48.0; cfg.bw_gbs = 696.0; cfg.tflops = 37.4;
            } else if (cfg.gpu == "a100" || cfg.gpu == "a100-40") {
                cfg.vram_gb = 40.0; cfg.bw_gbs = 1555.0; cfg.tflops = 19.5;
            } else if (cfg.gpu == "rtx5060") {
                cfg.vram_gb = 8.0; cfg.bw_gbs = 448.0; cfg.tflops = 23.0;
            } else if (cfg.gpu != "none") {
                throw std::runtime_error("unknown --gpu: " + cfg.gpu);
            }
        } else if (a == "--vram-gb") {
            cfg.vram_gb = parse_double(need(a), a);
        } else if (a == "--plan-speed") {
            cfg.plan_speed = parse_double(need(a), a);
        } else if (a == "--bw-gbs") {
            cfg.bw_gbs = parse_double(need(a), a);
        } else if (a == "--tflops") {
            cfg.tflops = parse_double(need(a), a);
        } else if (a == "--hot") {
            cfg.hot_neurons = parse_u64(need(a), a);
            cfg.hot_set = true;
        } else if (a == "--warm") {
            cfg.warm_neurons = parse_u64(need(a), a);
            cfg.warm_set = true;
        } else if (a == "--modules") {
            cfg.modules = uint32_t(parse_u64(need(a), a));
        } else if (a == "--degree") {
            cfg.degree = uint32_t(parse_u64(need(a), a));
        } else if (a == "--fanout") {
            cfg.warm_fanout = uint32_t(parse_u64(need(a), a));
        } else if (a == "--hot-fanout") {
            cfg.hot_fanout = uint32_t(parse_u64(need(a), a));
        } else if (a == "--hot-block") {
            cfg.hot_block = uint32_t(parse_u64(need(a), a));
        } else if (a == "--atlas") {
            std::string v = need(a);
            if (v == "legacy") { cfg.human_atlas = false; cfg.atlas = "legacy"; }
            else if (v == "human" || v == "biological") { cfg.human_atlas = true; cfg.atlas = "human"; }
            else if (v == "cortex") { cfg.human_atlas = true; cfg.atlas = "cortex"; }
            else throw std::runtime_error("unknown --atlas: " + v);
        } else if (a == "--mf-dt") {
            cfg.mf_dt_ms = parse_double(need(a), a);
        } else if (a == "--promote-ms") {
            cfg.promote_every_ms = parse_double(need(a), a);
        } else if (a == "--learn-ratio") {
            cfg.learn_ratio = parse_double(need(a), a);
        } else if (a == "--learn-hour") {
            cfg.learn_ratio = 8766.0;
        } else if (a == "--learn-day") {
            cfg.learn_ratio = 365.25;
        } else if (a == "--learn-years") {
            cfg.learn_years_target = parse_double(need(a), a);
        } else if (a == "--learn-within-hours") {
            cfg.learn_wall_hours = parse_double(need(a), a);
        } else if (a == "--learn-max") {
            cfg.learn_ratio = 1.0e14;
        } else if (a == "--learn-slots") {
            cfg.learn_slots = uint32_t(parse_u64(need(a), a));
        } else if (a == "--learn-ms") {
            cfg.learn_every_ms = parse_double(need(a), a);
        } else if (a == "--life") {
            cfg.life_days = uint32_t(parse_u64(need(a), a));
        } else if (a == "--feed") {
            cfg.feed_dir = need(a);
        } else if (a == "--start-date") {
            cfg.start_date = need(a);
        } else if (a == "--life-neural-ms") {
            cfg.life_neural_ms = parse_double(need(a), a);
        } else if (a == "--life-years") {
            cfg.life_years = uint32_t(parse_u64(need(a), a));
        } else if (a == "--life-speed") {
            cfg.life_speed = parse_double(need(a), a);
        } else if (a == "--life-focus-every") {
            cfg.life_focus_every = uint32_t(parse_u64(need(a), a));
        } else if (a == "--pc") {
            cfg.pc_dir = need(a);
        } else if (a == "--pc-desktop") {
            cfg.pc_desktop = true;
        } else if (a == "--eyes") {
            cfg.eye_dir = need(a);
        } else if (a == "--see") {
            cfg.see_image = need(a);
        } else if (a == "--skill") {
            cfg.skill_request = need(a);
        } else if (a == "--skill-kind") {
            cfg.skill_kind = need(a);
        } else if (a == "--computer-use") {
            cfg.computer_use = true;
        } else if (a == "--computer-actions") {
            cfg.computer_actions = need(a);
            cfg.computer_use = true;
        } else if (a == "--values") {
            cfg.values = need(a);
        } else if (a == "--mind") {
            cfg.mind_question = need(a);
        } else if (a == "--memory") {
            cfg.memory_dir = need(a);
        } else if (a == "--say") {
            cfg.say_text = need(a);
        } else if (a == "--chat") {
            cfg.chat = true;
        } else if (a == "--voice") {
            cfg.voice_path = need(a);
        } else if (a == "--speak") {
            cfg.speak = true;
        } else if (a == "--room") {
            cfg.room_days = uint32_t(parse_u64(need(a), a));
        } else if (a == "--room-dir") {
            cfg.room_dir = need(a);
        } else if (a == "--invent") {
            cfg.invent_brief = need(a);
        } else if (a == "--discover") {
            cfg.discover_target = need(a);
        } else if (a == "--work") {
            cfg.work_role = need(a);
        } else if (a == "--business") {
            cfg.business = need(a);
        } else if (a == "--shift-hours") {
            cfg.shift_hours = parse_double(need(a), a);
        } else if (a == "--work-days") {
            cfg.work_days = uint32_t(parse_u64(need(a), a));
        } else if (a == "--tasks") {
            cfg.tasks_path = need(a);
        } else if (a == "--output") {
            cfg.work_output = need(a);
        } else if (a == "--ask") {
            cfg.ask = need(a);
        } else if (a == "--brief") {
            cfg.brief = need(a);
        } else if (a == "--shift-neural-ms") {
            cfg.shift_neural_ms = parse_double(need(a), a);
        } else if (a == "--synapses") {
            cfg.synapse_capacity = uint32_t(parse_u64(need(a), a));
        } else if (a == "--syn-per-neuron") {
            cfg.initial_syn_per_neuron = uint32_t(parse_u64(need(a), a));
        } else if (a == "--grid") {
            cfg.grid = uint32_t(parse_u64(need(a), a));
        } else if (a == "--seed") {
            cfg.seed = parse_u64(need(a), a);
        } else if (a == "--scenario") {
            cfg.scenario = need(a);
        } else if (a == "--duration") {
            cfg.duration_s = parse_double(need(a), a);
        } else if (a == "--speed") {
            std::string v = need(a);
            if (v == "max" || v == "unbounded") cfg.realtime_factor = 0.0;
            else cfg.realtime_factor = parse_double(v, a);
        } else if (a == "--chem-dt") {
            cfg.chem_dt_ms = parse_double(need(a), a);
        } else if (a == "--viewer") {
            cfg.viewer = true;
        } else if (a == "--port") {
            cfg.port = uint16_t(parse_u64(need(a), a));
        } else if (a == "--web-root") {
            cfg.web_root = need(a);
        } else if (a == "--load") {
            cfg.load_path = need(a);
        } else if (a == "--save") {
            cfg.save_path = need(a);
        } else if (a == "--checkpoint-every") {
            cfg.checkpoint_every_s = parse_double(need(a), a);
        } else if (a == "--report") {
            cfg.report_path = need(a);
        } else if (a == "--cuda") {
            cfg.require_cuda = true;
            cfg.disable_cuda = false;
        } else if (a == "--cpu") {
            cfg.disable_cuda = true;
            cfg.require_cuda = false;
        } else if (a == "--memory-map") {
            cfg.memory_map_only = true;
        } else if (a == "--quiet") {
            cfg.quiet = true;
        } else if (a == "--ablate-dopamine") {
            cfg.ablate_dopamine = true;
        } else if (a == "--ablate-acetylcholine") {
            cfg.ablate_acetylcholine = true;
        } else if (a == "--threads") {
            cfg.threads = uint32_t(parse_u64(need(a), a));
        } else {
            throw std::runtime_error("unknown option: " + a);
        }
    }
    if (!(cfg.scale > 0.0 && cfg.scale <= 100.0)) {
        throw std::runtime_error("--scale must be in (0, 100]");
    }
    if (cfg.scale != 1.0) {
        const double scaled = double(cfg.neurons) * cfg.scale;
        if (!(scaled >= 1.0 && scaled <= 1.0e13)) {
            throw std::runtime_error("--scale x --neurons must land in [1, 1e13]");
        }
        cfg.neurons = uint64_t(std::llround(scaled));
    }
    validate_config(cfg);
    return cfg;
}

void validate_config(Config& cfg) {
    if (!(cfg.scale > 0.0 && cfg.scale <= 100.0)) {
        throw std::runtime_error("--scale must be in (0, 100]");
    }
    if (cfg.neurons < 16000ull) {
        throw std::runtime_error("--neurons must be at least 16000 for the core brain circuits");
    }
    if (cfg.grid < 16 || cfg.grid > 256) {
        throw std::runtime_error("--grid must be between 16 and 256");
    }
    if (cfg.realtime_factor < 0.0) {
        throw std::runtime_error("--speed must be non-negative or max");
    }
    if (cfg.duration_s < 0.0) {
        throw std::runtime_error("--duration must be non-negative");
    }
    if (cfg.port < 1024) {
        throw std::runtime_error("--port must be >= 1024");
    }
    if (cfg.scenario != "free" && cfg.scenario != "stage1" && cfg.scenario != "stage2" && cfg.scenario != "stage3") {
        throw std::runtime_error("unknown scenario: " + cfg.scenario);
    }
    if (cfg.require_cuda && cfg.disable_cuda) {
        throw std::runtime_error("--cuda and --cpu are mutually exclusive");
    }
    if (!is_tiered(cfg)) {
        if (cfg.neurons > 2000000ull) {
            throw std::runtime_error("--neurons above 2000000 is outside the explicit simulator memory plan; use --mode tiered or auto");
        }
        if (cfg.synapse_capacity == 0) {
            cfg.synapse_capacity = uint32_t(synapse_capacity_for(cfg));
        }
        uint64_t initial = cfg.neurons * uint64_t(cfg.initial_syn_per_neuron);
        if (initial > uint64_t(cfg.synapse_capacity)) {
            throw std::runtime_error("synapse capacity is smaller than initial synapses");
        }
        if (cfg.synapse_capacity > 600000000u) {
            throw std::runtime_error("synapse capacity above 600M exceeds the 44 GB VRAM budget");
        }
        if (!(cfg.chem_dt_ms >= 5.0 && cfg.chem_dt_ms <= 100.0)) {
            throw std::runtime_error("--chem-dt must be between 5 and 100 ms");
        }
        return;
    }
    if (cfg.viewer) throw std::runtime_error("--viewer is only available in explicit mode");
    if (cfg.scenario != "free") throw std::runtime_error("tiered mode supports --scenario free only");
    if (cfg.neurons > 10000000000000ull) {
        throw std::runtime_error("--neurons above 1e13 exceeds the tiered census range");
    }
    if (!(cfg.vram_gb >= 4.0 && cfg.vram_gb <= 192.0)) {
        throw std::runtime_error("--vram-gb must be between 4 and 192");
    }
    if (!(cfg.plan_speed > 0.0 && cfg.plan_speed <= 100.0)) {
        throw std::runtime_error("--plan-speed must be in (0, 100]");
    }
    if (cfg.bw_gbs < 0.0 || cfg.tflops < 0.0) {
        throw std::runtime_error("--bw-gbs and --tflops must be non-negative");
    }
    if (cfg.modules != 0 && (cfg.modules < 8 || cfg.modules > (1u << 20))) {
        throw std::runtime_error("--modules must be 0 (auto) or between 8 and 1048576");
    }
    if (cfg.degree < 1 || cfg.degree > 64) {
        throw std::runtime_error("--degree must be between 1 and 64");
    }
    if (cfg.warm_fanout < 1 || cfg.warm_fanout > 1024) {
        throw std::runtime_error("--fanout must be between 1 and 1024");
    }
    if (cfg.hot_fanout < 1 || cfg.hot_fanout > 256) {
        throw std::runtime_error("--hot-fanout must be between 1 and 256");
    }
    if (cfg.hot_block < 8 || cfg.hot_block > 65536 || (cfg.hot_block & (cfg.hot_block - 1)) != 0) {
        throw std::runtime_error("--hot-block must be a power of two between 8 and 65536");
    }
    if (cfg.warm_delay < 2 || cfg.warm_delay > 32 || cfg.hot_delay < 2 || cfg.hot_delay > 32) {
        throw std::runtime_error("ring depth must be between 2 and 32");
    }
    if (!(cfg.warm_rate_hz > 0.05 && cfg.warm_rate_hz <= 100.0) || !(cfg.hot_rate_hz > 0.05 && cfg.hot_rate_hz <= 100.0)) {
        throw std::runtime_error("tier rates must be in (0.05, 100] Hz");
    }
    if (!(cfg.mf_dt_ms >= 0.5 && cfg.mf_dt_ms <= 10.0)) {
        throw std::runtime_error("--mf-dt must be between 0.5 and 10 ms");
    }
    if (!(cfg.promote_every_ms >= 10.0 && cfg.promote_every_ms <= 10000.0)) {
        throw std::runtime_error("--promote-ms must be between 10 and 10000");
    }
    if (cfg.learn_years_target < 0.0) throw std::runtime_error("--learn-years must be positive");
    if (cfg.learn_years_target > 0.0) {
        if (cfg.learn_years_target > 1.0e10) throw std::runtime_error("--learn-years must be at most 1e10");
        if (!(cfg.learn_wall_hours > 0.0 && cfg.learn_wall_hours <= 1.0e6)) throw std::runtime_error("--learn-within-hours must be positive and at most 1e6");
        cfg.learn_ratio = cfg.learn_years_target * 31557600.0 / (cfg.learn_wall_hours * 3600.0);
    }
    if (!(cfg.learn_ratio >= 1.0 && cfg.learn_ratio <= 1.0e14)) {
        throw std::runtime_error("--learn-ratio must be between 1 (biological) and 1e14 (use --learn-years N --learn-within-hours H for a target)");
    }
    if (cfg.learn_slots > 32) {
        throw std::runtime_error("--learn-slots must be between 0 and 32");
    }
    if (!(cfg.learn_every_ms >= 1.0 && cfg.learn_every_ms <= 1000.0)) {
        throw std::runtime_error("--learn-ms must be between 1 and 1000");
    }
    const bool life_mode = cfg.life_days > 0 || cfg.life_years > 0;
    const bool work_mode = !cfg.work_role.empty() || !cfg.ask.empty() || !cfg.tasks_path.empty();
    if (life_mode && work_mode) throw std::runtime_error("--life and --work cannot be combined");
    if (cfg.see_image.empty() && cfg.eye_dir.empty()) throw std::runtime_error("--eyes must not be empty");
    if (life_mode || work_mode) {
        if (!is_tiered(cfg)) throw std::runtime_error("life/work modes require tiered mode (--mode tiered or auto with >2e6 neurons)");
        if (cfg.scenario != "free") throw std::runtime_error("life/work modes use the world, not explicit scenarios");
        if (cfg.life_days > 3650u) throw std::runtime_error("--life must be at most 3650 days");
        if (cfg.life_days > 0 && cfg.life_years > 0) throw std::runtime_error("--life and --life-years are mutually exclusive");
        if (cfg.life_years > 120u) throw std::runtime_error("--life-years must be between 1 and 120");
        if (cfg.room_days > 100000u) throw std::runtime_error("--room days must be at most 100000");
        if (cfg.room_days > 0 && (cfg.life_days > 0 || cfg.life_years > 0 || !cfg.work_role.empty())) {
            throw std::runtime_error("--room cannot be combined with --life or --work");
        }
        if (cfg.life_speed < 0.0) throw std::runtime_error("--life-speed must be non-negative (0 = max)");
        if (cfg.life_focus_every > 3650u) throw std::runtime_error("--life-focus-every must be at most 3650");
        if (cfg.feed_dir.empty()) throw std::runtime_error("--feed must not be empty");
        if (cfg.start_date.size() != 10 || cfg.start_date[4] != '-' || cfg.start_date[7] != '-') {
            throw std::runtime_error("--start-date must be YYYY-MM-DD");
        }
        if (!(cfg.life_neural_ms >= 5.0 && cfg.life_neural_ms <= 2000.0)) throw std::runtime_error("--life-neural-ms must be between 5 and 2000");
        if (!(cfg.shift_neural_ms >= 5.0 && cfg.shift_neural_ms <= 2000.0)) throw std::runtime_error("--shift-neural-ms must be between 5 and 2000");
        if (!cfg.work_role.empty() && cfg.work_role != "owner" && cfg.work_role != "employee") {
            throw std::runtime_error("--work must be owner or employee");
        }
        if (cfg.business != "bakery" && cfg.business != "bookshop" && cfg.business != "tutoring" && cfg.business != "repair" && cfg.business != "studio") {
            throw std::runtime_error("unknown --business (bakery | bookshop | tutoring | repair | studio)");
        }
        if (!(cfg.shift_hours >= 0.25 && cfg.shift_hours <= 16.0)) throw std::runtime_error("--shift-hours must be between 0.25 and 16");
        if (cfg.work_days > 365u) throw std::runtime_error("--work-days must be at most 365");
        if (!cfg.skill_kind.empty()) {
            const std::string k = cfg.skill_kind;
            if (k != "code" && k != "science" && k != "design" && k != "web" && k != "data" && k != "writing" && k != "qa") {
                throw std::runtime_error("unknown --skill-kind (code | science | design | web | data | writing | qa)");
            }
        }
        if (cfg.computer_use) {
            if (cfg.pc_dir.empty()) throw std::runtime_error("--computer-use requires --pc DIR");
            if (!cfg.pc_desktop) throw std::runtime_error("--computer-use requires --pc-desktop");
        }
    }
    if (cfg.warm_neurons > cfg.neurons || cfg.hot_neurons > cfg.neurons) {
        throw std::runtime_error("tier neuron counts cannot exceed --neurons");
    }
    if (cfg.warm_neurons + cfg.hot_neurons > cfg.neurons) {
        throw std::runtime_error("warm + hot tiers cannot exceed --neurons");
    }
}

}
