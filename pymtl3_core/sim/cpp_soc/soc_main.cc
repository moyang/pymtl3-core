// =========================================================================
// soc_main.cc
// =========================================================================
// Zero-Python C++17 QEMU-virt-compatible SoC driver linked directly with
// `RV64GCLinuxCoreRTL` translated via PyMTL3's `sim_cpp` pass.
//
// Matches `rv64gc_linux/soc/soc_cl.py` cycle-for-cycle and bit-for-bit:
//   - BootROM + embedded DTB (0x0000_1000, 64 KiB)
//   - SiFive Test Finisher   (0x0010_0000, poweroff=0x5555, fail=0x3333)
//   - CLINT                  (0x0200_0000, msip, mtimecmp, mtime)
//   - SiFive PLIC            (0x0C00_0000, 31 sources, M & S contexts)
//   - NS16550A UART          (0x1000_0000, IRQ #10, stdout/log/stdin)
//   - DRAM                   (0x8000_0000, configurable size)
//
// Author : Moyang Wang (moyangwang@gmail.com)
// =========================================================================

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "rv64gc_core_ports.hh"
#include "rv64gc_core_simcpp.hh"

using namespace pymtl_rv64gc;
using namespace rv64gc_ports;

namespace {

// Physical memory map constants (must match rv64gc_linux/soc/memory_map.py)
static constexpr uint64_t BOOTROM_BASE = 0x00001000ULL;
static constexpr uint64_t BOOTROM_SIZE = 0x00010000ULL;
static constexpr uint64_t SYSCON_BASE  = 0x00100000ULL;
static constexpr uint64_t SYSCON_SIZE  = 0x00001000ULL;
static constexpr uint64_t CLINT_BASE   = 0x02000000ULL;
static constexpr uint64_t CLINT_SIZE   = 0x00010000ULL;
static constexpr uint64_t PLIC_BASE    = 0x0C000000ULL;
static constexpr uint64_t PLIC_SIZE    = 0x04000000ULL;
static constexpr uint64_t UART_BASE    = 0x10000000ULL;
static constexpr uint64_t UART_SIZE    = 0x00000100ULL;
static constexpr uint64_t DRAM_BASE    = 0x80000000ULL;
static constexpr uint32_t UART_IRQ_ID  = 10U;

static constexpr uint64_t MEM_TYPE_READ  = 0ULL;
static constexpr uint64_t MEM_TYPE_WRITE = 1ULL;

struct Clint {
    uint64_t mtime_div = 10;
    uint64_t div_cnt   = 0;
    uint32_t msip      = 0;
    uint64_t mtime     = 0;
    uint64_t mtimecmp  = ~uint64_t(0);

    inline void tick() {
        if (++div_cnt >= mtime_div) {
            div_cnt = 0;
            ++mtime;
        }
    }

    inline uint64_t msipIrq() const { return msip & 1U; }
    inline uint64_t mtipIrq() const { return (mtime >= mtimecmp) ? 1ULL : 0ULL; }

    uint64_t read(uint64_t off, uint32_t size) const {
        uint64_t val = 0;
        if (off == 0x0000ULL) {
            val = msip & 1U;
        } else if (off >= 0x4000ULL && off < 0x4008ULL) {
            val = mtimecmp >> ((off - 0x4000ULL) * 8ULL);
        } else if (off >= 0xBFF8ULL && off < 0xC000ULL) {
            val = mtime >> ((off - 0xBFF8ULL) * 8ULL);
        }
        if (size < 8) val &= ((uint64_t(1) << (size * 8)) - 1ULL);
        return val;
    }

    void write(uint64_t off, uint32_t size, uint64_t data) {
        uint64_t mask = (size >= 8) ? ~uint64_t(0) : ((uint64_t(1) << (size * 8)) - 1ULL);
        data &= mask;
        if (off == 0x0000ULL) {
            msip = static_cast<uint32_t>(data & 1ULL);
        } else if (off >= 0x4000ULL && off < 0x4008ULL) {
            uint64_t shift = (off - 0x4000ULL) * 8ULL;
            uint64_t wmask = mask << shift;
            mtimecmp = (mtimecmp & ~wmask) | ((data << shift) & wmask);
        } else if (off >= 0xBFF8ULL && off < 0xC000ULL) {
            uint64_t shift = (off - 0xBFF8ULL) * 8ULL;
            uint64_t wmask = mask << shift;
            mtime = (mtime & ~wmask) | ((data << shift) & wmask);
        }
    }
};

struct Plic {
    uint32_t priority[32] = {};
    uint32_t enable[2]    = {};
    uint32_t threshold[2] = {};
    uint32_t claimed      = 0;
    uint32_t irq_lines    = 0;

    inline void setIrqLevel(uint32_t id, bool level) {
        if (id >= 1 && id < 32) {
            if (level) irq_lines |= (1U << id);
            else       irq_lines &= ~(1U << id);
        }
    }

    inline uint32_t pending() const {
        return (irq_lines & ~claimed) & 0xFFFFFFFEU;
    }

    uint32_t bestIrq(int ctx) const {
        uint32_t active = pending() & enable[ctx];
        if (!active) return 0;
        uint32_t best_id = 0;
        uint32_t best_prio = threshold[ctx];
        for (uint32_t id = 1; id < 32; ++id) {
            if (active & (1U << id)) {
                if (priority[id] > best_prio) {
                    best_prio = priority[id];
                    best_id = id;
                }
            }
        }
        return best_id;
    }

    inline uint64_t meip() const { return bestIrq(0) != 0 ? 1ULL : 0ULL; }
    inline uint64_t seip() const { return bestIrq(1) != 0 ? 1ULL : 0ULL; }

    uint64_t read(uint64_t off, uint32_t size) {
        uint32_t val = 0;
        if (off >= 0x000004ULL && off < 0x000080ULL) {
            uint32_t id = static_cast<uint32_t>(off >> 2);
            if (id < 32) val = priority[id];
        } else if (off == 0x001000ULL) {
            val = pending();
        } else if (off == 0x002000ULL) {
            val = enable[0];
        } else if (off == 0x002080ULL) {
            val = enable[1];
        } else if (off == 0x200000ULL) {
            val = threshold[0];
        } else if (off == 0x200004ULL) {
            uint32_t id = bestIrq(0);
            if (id != 0) claimed |= (1U << id);
            val = id;
        } else if (off == 0x201000ULL) {
            val = threshold[1];
        } else if (off == 0x201004ULL) {
            uint32_t id = bestIrq(1);
            if (id != 0) claimed |= (1U << id);
            val = id;
        }
        uint64_t res = val;
        if (size < 8) res &= ((uint64_t(1) << (size * 8)) - 1ULL);
        return res;
    }

    void write(uint64_t off, uint32_t size, uint64_t data) {
        uint64_t mask = (size >= 8) ? ~uint64_t(0) : ((uint64_t(1) << (size * 8)) - 1ULL);
        uint32_t d = static_cast<uint32_t>(data & mask & 0xFFFFFFFFULL);
        if (off >= 0x000004ULL && off < 0x000080ULL) {
            uint32_t id = static_cast<uint32_t>(off >> 2);
            if (id < 32) priority[id] = d & 0x7U;
        } else if (off == 0x002000ULL) {
            enable[0] = d & 0xFFFFFFFEU;
        } else if (off == 0x002080ULL) {
            enable[1] = d & 0xFFFFFFFEU;
        } else if (off == 0x200000ULL) {
            threshold[0] = d & 0x7U;
        } else if (off == 0x200004ULL) {
            if (d >= 1 && d < 32 && (enable[0] & (1U << d))) claimed &= ~(1U << d);
        } else if (off == 0x201000ULL) {
            threshold[1] = d & 0x7U;
        } else if (off == 0x201004ULL) {
            if (d >= 1 && d < 32 && (enable[1] & (1U << d))) claimed &= ~(1U << d);
        }
    }
};

struct Uart16550 {
    uint8_t ier = 0, fcr = 0, lcr = 0, mcr = 0, scr = 0, dll = 0, dlm = 0;
    bool thre_ip = false;
    uint32_t tx_irq_delay = 0;
    bool echo_stdout = true;
    std::deque<uint8_t> rx_fifo;
    std::string tx_log;
    std::ofstream* log_file = nullptr;

    inline void tick() {
        if (tx_irq_delay > 0) {
            if (--tx_irq_delay == 0) {
                thre_ip = true;
            }
        }
    }

    inline bool irqLevel() const {
        bool rx = ((ier & 0x01U) != 0) && !rx_fifo.empty();
        bool tx = ((ier & 0x02U) != 0) && thre_ip;
        return rx || tx;
    }

    uint64_t read(uint64_t off, uint32_t size) {
        uint8_t reg = static_cast<uint8_t>(off & 7ULL);
        bool dlab = (lcr & 0x80U) != 0;
        uint8_t val = 0;
        switch (reg) {
            case 0:
                if (dlab) val = dll;
                else if (!rx_fifo.empty()) { val = rx_fifo.front(); rx_fifo.pop_front(); }
                break;
            case 1:
                val = dlab ? dlm : ier;
                break;
            case 2: {
                uint8_t fb = (fcr & 0x01U) ? 0xC0U : 0x00U;
                if ((ier & 0x01U) && !rx_fifo.empty()) {
                    val = fb | 0x04U;
                } else if ((ier & 0x02U) && thre_ip) {
                    val = fb | 0x02U;
                    thre_ip = false;
                } else {
                    val = fb | 0x01U;
                }
                break;
            }
            case 3: val = lcr; break;
            case 4: val = mcr; break;
            case 5: val = 0x60U | (rx_fifo.empty() ? 0x00U : 0x01U); break;
            case 6:
                if (mcr & 0x10U) {
                    val = static_cast<uint8_t>(
                        (((mcr >> 3) & 1U) << 7) |
                        (((mcr >> 2) & 1U) << 6) |
                        ((mcr & 1U) << 5) |
                        (((mcr >> 1) & 1U) << 4)
                    );
                } else {
                    val = 0xB0U;
                }
                break;
            case 7: val = scr; break;
        }
        (void)size;
        return val;
    }

    void write(uint64_t off, uint32_t size, uint64_t data) {
        uint8_t reg = static_cast<uint8_t>(off & 7ULL);
        uint8_t byte = static_cast<uint8_t>(data & 0xFFULL);
        bool dlab = (lcr & 0x80U) != 0;
        (void)size;
        switch (reg) {
            case 0:
                if (dlab) {
                    dll = byte;
                } else if (mcr & 0x10U) {
                    rx_fifo.push_back(byte);
                    thre_ip = false;
                    tx_irq_delay = 64;
                } else {
                    tx_log.push_back(static_cast<char>(byte));
                    if (echo_stdout) {
                        std::fputc(byte, stdout);
                        std::fflush(stdout);
                    }
                    if (log_file && log_file->is_open()) {
                        log_file->put(static_cast<char>(byte));
                        log_file->flush();
                    }
                    thre_ip = false;
                    tx_irq_delay = 64;
                }
                break;
            case 1:
                if (dlab) {
                    dlm = byte;
                } else {
                    ier = byte & 0x0FU;
                    if ((ier & 0x02U) && tx_irq_delay == 0) thre_ip = true;
                }
                break;
            case 2:
                fcr = byte;
                if (byte & 0x02U) rx_fifo.clear();
                break;
            case 3: lcr = byte; break;
            case 4: mcr = byte; break;
            case 7: scr = byte; break;
            default: break;
        }
    }
};

struct LinuxBusCpp {
    std::vector<uint8_t> dram;
    std::vector<uint8_t> bootrom;
    Clint clint;
    Plic plic;
    Uart16550 uart;

    bool poweroff_requested = false;
    bool reboot_requested   = false;
    int  exit_code          = 0;

    explicit LinuxBusCpp(size_t dram_bytes, uint64_t mtime_div)
        : dram(dram_bytes, 0), bootrom(BOOTROM_SIZE, 0) {
        clint.mtime_div = mtime_div;
    }

    inline void tick() {
        clint.tick();
        uart.tick();
        plic.setIrqLevel(UART_IRQ_ID, uart.irqLevel());
    }

    inline uint64_t read(uint64_t addr, uint32_t size, uint64_t& fault) {
        fault = 0;
        // Fast path: DRAM
        if (__builtin_expect(addr >= DRAM_BASE && (addr - DRAM_BASE) + size <= dram.size(), 1)) {
            const uint8_t* p = dram.data() + (addr - DRAM_BASE);
            uint64_t val = 0;
            std::memcpy(&val, p, size);
            return val;
        }
        // BootROM
        if (addr >= BOOTROM_BASE && (addr - BOOTROM_BASE) + size <= bootrom.size()) {
            const uint8_t* p = bootrom.data() + (addr - BOOTROM_BASE);
            uint64_t val = 0;
            std::memcpy(&val, p, size);
            return val;
        }
        if (addr >= UART_BASE && addr < UART_BASE + UART_SIZE) {
            uint64_t v = uart.read(addr - UART_BASE, size);
            plic.setIrqLevel(UART_IRQ_ID, uart.irqLevel());
            return v;
        }
        if (addr >= CLINT_BASE && addr < CLINT_BASE + CLINT_SIZE) {
            return clint.read(addr - CLINT_BASE, size);
        }
        if (addr >= PLIC_BASE && addr < PLIC_BASE + PLIC_SIZE) {
            return plic.read(addr - PLIC_BASE, size);
        }
        if (addr >= SYSCON_BASE && addr < SYSCON_BASE + SYSCON_SIZE) {
            return 0;
        }
        fault = 1;
        return 0;
    }

    inline uint64_t write(uint64_t addr, uint32_t size, uint64_t data) {
        if (__builtin_expect(addr >= DRAM_BASE && (addr - DRAM_BASE) + size <= dram.size(), 1)) {
            uint8_t* p = dram.data() + (addr - DRAM_BASE);
            std::memcpy(p, &data, size);
            return 0;
        }
        if (addr >= UART_BASE && addr < UART_BASE + UART_SIZE) {
            uart.write(addr - UART_BASE, size, data);
            plic.setIrqLevel(UART_IRQ_ID, uart.irqLevel());
            return 0;
        }
        if (addr >= CLINT_BASE && addr < CLINT_BASE + CLINT_SIZE) {
            clint.write(addr - CLINT_BASE, size, data);
            return 0;
        }
        if (addr >= PLIC_BASE && addr < PLIC_BASE + PLIC_SIZE) {
            plic.write(addr - PLIC_BASE, size, data);
            return 0;
        }
        if (addr >= SYSCON_BASE && addr < SYSCON_BASE + SYSCON_SIZE) {
            uint32_t code = static_cast<uint32_t>(data & 0xFFFFULL);
            if (code == 0x5555U) {
                poweroff_requested = true;
                exit_code = 0;
            } else if (code == 0x3333U) {
                poweroff_requested = true;
                uint32_t hi = static_cast<uint32_t>((data >> 16) & 0xFFFFULL);
                exit_code = hi ? static_cast<int>(hi) : 1;
            } else if (code == 0x7777U) {
                reboot_requested = true;
            }
            return 0;
        }
        return 1;
    }
};

bool loadFileInto(const std::string& path, uint8_t* dst, size_t max_bytes, size_t& out_size) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "ERROR: Failed to open file: %s\n", path.c_str());
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 0 || static_cast<size_t>(sz) > max_bytes) {
        std::fprintf(stderr, "ERROR: File %s (%lld bytes) exceeds capacity (%zu bytes)\n",
                     path.c_str(), static_cast<long long>(sz), max_bytes);
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(dst), sz)) {
        std::fprintf(stderr, "ERROR: Failed to read file: %s\n", path.c_str());
        return false;
    }
    out_size = static_cast<size_t>(sz);
    return true;
}

uint64_t parseU64(const char* s) {
    return std::strtoull(s, nullptr, 0);
}

} // namespace

int main(int argc, char** argv) {
    size_t dram_bytes = 128ULL * 1024ULL * 1024ULL;
    uint64_t mtime_div = 10;
    uint64_t max_cycles = 500000000ULL;
    uint64_t reset_pc = BOOTROM_BASE;
    uint64_t bios_addr = DRAM_BASE;
    uint64_t kernel_addr = DRAM_BASE + 0x00200000ULL;
    uint64_t initrd_addr = DRAM_BASE + 0x04000000ULL;

    std::string bootrom_path;
    std::string bios_path;
    std::string kernel_path;
    std::string initrd_path;
    std::string uart_log_path;
    std::string stdin_str;
    std::string stdin_trigger;
    std::string stop_on_text;
    bool quiet = false;
    bool print_stats = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing argument for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--dram-mb")          dram_bytes = static_cast<size_t>(parseU64(needVal("--dram-mb"))) * 1024ULL * 1024ULL;
        else if (arg == "--dram-bytes")  dram_bytes = static_cast<size_t>(parseU64(needVal("--dram-bytes")));
        else if (arg == "--mtime-div")   mtime_div = parseU64(needVal("--mtime-div"));
        else if (arg == "--max-cycles")  max_cycles = parseU64(needVal("--max-cycles"));
        else if (arg == "--reset-pc")    reset_pc = parseU64(needVal("--reset-pc"));
        else if (arg == "--bootrom")     bootrom_path = needVal("--bootrom");
        else if (arg == "--bios")        bios_path = needVal("--bios");
        else if (arg == "--bios-addr")   bios_addr = parseU64(needVal("--bios-addr"));
        else if (arg == "--kernel")      kernel_path = needVal("--kernel");
        else if (arg == "--kernel-addr") kernel_addr = parseU64(needVal("--kernel-addr"));
        else if (arg == "--initrd")      initrd_path = needVal("--initrd");
        else if (arg == "--initrd-addr") initrd_addr = parseU64(needVal("--initrd-addr"));
        else if (arg == "--uart-log")    uart_log_path = needVal("--uart-log");
        else if (arg == "--stdin-text")  stdin_str = needVal("--stdin-text");
        else if (arg == "--stdin-after") stdin_trigger = needVal("--stdin-after");
        else if (arg == "--stop-on")     stop_on_text = needVal("--stop-on");
        else if (arg == "--quiet")       quiet = true;
        else if (arg == "--no-stats")    print_stats = false;
        else {
            std::fprintf(stderr, "Unknown flag: %s\n", arg.c_str());
            return 2;
        }
    }

    if (dram_bytes == 0) {
        std::fprintf(stderr, "ERROR: DRAM size must be > 0 bytes\n");
        return 2;
    }
    if (mtime_div == 0) {
        std::fprintf(stderr, "ERROR: --mtime-div must be >= 1\n");
        return 2;
    }

    LinuxBusCpp bus(dram_bytes, mtime_div);
    bus.uart.echo_stdout = !quiet;

    std::ofstream uart_log_file;
    if (!uart_log_path.empty()) {
        uart_log_file.open(uart_log_path, std::ios::binary | std::ios::trunc);
        bus.uart.log_file = &uart_log_file;
    }

    size_t loaded = 0;
    if (!bootrom_path.empty()) {
        if (!loadFileInto(bootrom_path, bus.bootrom.data(), bus.bootrom.size(), loaded)) return 2;
    }
    if (!bios_path.empty()) {
        if (bios_addr < DRAM_BASE || bios_addr >= DRAM_BASE + bus.dram.size()) {
            std::fprintf(stderr, "ERROR: --bios-addr 0x%llx outside DRAM\n", static_cast<unsigned long long>(bios_addr));
            return 2;
        }
        size_t off = static_cast<size_t>(bios_addr - DRAM_BASE);
        if (!loadFileInto(bios_path, bus.dram.data() + off, bus.dram.size() - off, loaded)) return 2;
    }
    if (!kernel_path.empty()) {
        if (kernel_addr < DRAM_BASE || kernel_addr >= DRAM_BASE + bus.dram.size()) {
            std::fprintf(stderr, "ERROR: --kernel-addr 0x%llx outside DRAM\n", static_cast<unsigned long long>(kernel_addr));
            return 2;
        }
        size_t off = static_cast<size_t>(kernel_addr - DRAM_BASE);
        if (!loadFileInto(kernel_path, bus.dram.data() + off, bus.dram.size() - off, loaded)) return 2;
    }
    if (!initrd_path.empty()) {
        if (initrd_addr < DRAM_BASE || initrd_addr >= DRAM_BASE + bus.dram.size()) {
            std::fprintf(stderr, "ERROR: --initrd-addr 0x%llx outside DRAM\n", static_cast<unsigned long long>(initrd_addr));
            return 2;
        }
        size_t off = static_cast<size_t>(initrd_addr - DRAM_BASE);
        if (!loadFileInto(initrd_path, bus.dram.data() + off, bus.dram.size() - off, loaded)) return 2;
    }

    RV64GCCoreSimCpp core;

    // Constant & initial port setup
    core.writeU64(SLOT_core_id, 0);
    core.writeU64(SLOT_reset_pc, reset_pc);
    core.writeU64(SLOT_imem__req__rdy, 1);
    core.writeU64(SLOT_dmem__req__rdy, 1);
    core.writeU64(SLOT_imem__resp__val, 0);
    core.writeU64(SLOT_dmem__resp__val, 0);
    core.writeU64(SLOT_mngr2proc__val, 0);
    core.writeU64(SLOT_mngr2proc__msg, 0);
    core.writeU64(SLOT_proc2mngr__rdy, 1);
    core.writeU64(SLOT_mtime, 0);
    core.writeU64(SLOT_meip, 0);
    core.writeU64(SLOT_seip, 0);
    core.writeU64(SLOT_mtip, 0);
    core.writeU64(SLOT_msip, 0);

    // Match PyMTL3 sim_reset(): 2 cycles with reset=1, then reset=0 + evalComb()
    core.writeU64(SLOT_reset, 1);
    core.evalComb();
    core.tickFf();
    core.evalComb();
    core.tickFf();
    core.writeU64(SLOT_reset, 0);
    core.evalComb();

    bool stdin_injected = stdin_str.empty();
    if (!stdin_injected && stdin_trigger.empty()) {
        for (char c : stdin_str) bus.uart.rx_fifo.push_back(static_cast<uint8_t>(c));
        stdin_injected = true;
    }

    auto t0 = std::chrono::steady_clock::now();
    uint64_t cycle = 0;
    bool stopped_on_text = false;
    bool imem_resp_val = false;
    bool dmem_resp_val = false;

    for (; cycle < max_cycles; ++cycle) {
        // 1. Sample core's current combinational outputs
        const uint64_t imem_val      = core.readU64(SLOT_imem__req__val);
        const uint64_t imem_resp_rdy = core.readU64(SLOT_imem__resp__rdy);
        const uint64_t imem_addr     = core.readU64(SLOT_imem__req__msg__addr);
        const uint64_t imem_opq      = core.readU64(SLOT_imem__req__msg__opaque);

        const uint64_t dmem_val      = core.readU64(SLOT_dmem__req__val);
        const uint64_t dmem_resp_rdy = core.readU64(SLOT_dmem__resp__rdy);
        const uint64_t dmem_type     = core.readU64(SLOT_dmem__req__msg__type_);
        const uint64_t dmem_opq      = core.readU64(SLOT_dmem__req__msg__opaque);
        const uint64_t dmem_addr     = core.readU64(SLOT_dmem__req__msg__addr);
        const uint64_t dmem_len      = core.readU64(SLOT_dmem__req__msg__len);
        const uint64_t dmem_data     = core.readU64(SLOT_dmem__req__msg__data);

        const bool imem_accept = imem_val && (!imem_resp_val || imem_resp_rdy);
        const bool dmem_accept = dmem_val && (!dmem_resp_val || dmem_resp_rdy);

        // 2. Clock edge: core FF tick + SoC bus tick
        core.tickFf();
        bus.tick();

        if (imem_accept) {
            uint64_t fault = 0;
            uint64_t rdata = bus.read(imem_addr, 8, fault);
            imem_resp_val = true;
            core.writeU64(SLOT_imem__resp__val, 1);
            core.writeU64(SLOT_imem__resp__msg__type_, MEM_TYPE_READ);
            core.writeU64(SLOT_imem__resp__msg__opaque, imem_opq);
            core.writeU64(SLOT_imem__resp__msg__test, fault);
            core.writeU64(SLOT_imem__resp__msg__len, 0);
            core.writeU64(SLOT_imem__resp__msg__data, rdata);
        } else if (imem_resp_rdy) {
            imem_resp_val = false;
            core.writeU64(SLOT_imem__resp__val, 0);
        }

        if (dmem_accept) {
            uint32_t sz = (dmem_len == 0) ? 8U : static_cast<uint32_t>(dmem_len);
            dmem_resp_val = true;
            if (dmem_type == MEM_TYPE_WRITE) {
                uint64_t fault = bus.write(dmem_addr, sz, dmem_data);
                core.writeU64(SLOT_dmem__resp__val, 1);
                core.writeU64(SLOT_dmem__resp__msg__type_, MEM_TYPE_WRITE);
                core.writeU64(SLOT_dmem__resp__msg__opaque, dmem_opq);
                core.writeU64(SLOT_dmem__resp__msg__test, fault);
                core.writeU64(SLOT_dmem__resp__msg__len, dmem_len);
                core.writeU64(SLOT_dmem__resp__msg__data, 0);
            } else {
                uint64_t fault = 0;
                uint64_t rdata = bus.read(dmem_addr, sz, fault);
                core.writeU64(SLOT_dmem__resp__val, 1);
                core.writeU64(SLOT_dmem__resp__msg__type_, MEM_TYPE_READ);
                core.writeU64(SLOT_dmem__resp__msg__opaque, dmem_opq);
                core.writeU64(SLOT_dmem__resp__msg__test, fault);
                core.writeU64(SLOT_dmem__resp__msg__len, dmem_len);
                core.writeU64(SLOT_dmem__resp__msg__data, rdata);
            }
        } else if (dmem_resp_rdy) {
            dmem_resp_val = false;
            core.writeU64(SLOT_dmem__resp__val, 0);
        }

        core.writeU64(SLOT_mtime, bus.clint.mtime);
        core.writeU64(SLOT_meip,  bus.plic.meip());
        core.writeU64(SLOT_seip,  bus.plic.seip());
        core.writeU64(SLOT_mtip,  bus.clint.mtipIrq());
        core.writeU64(SLOT_msip,  bus.clint.msipIrq());

        // 3. Evaluate combinational logic for next cycle and update req.rdy
        core.evalComb();
        const uint64_t next_imem_rdy = (!imem_resp_val || core.readU64(SLOT_imem__resp__rdy)) ? 1ULL : 0ULL;
        const uint64_t next_dmem_rdy = (!dmem_resp_val || core.readU64(SLOT_dmem__resp__rdy)) ? 1ULL : 0ULL;
        if (next_imem_rdy != core.readU64(SLOT_imem__req__rdy) ||
            next_dmem_rdy != core.readU64(SLOT_dmem__req__rdy)) {
            core.writeU64(SLOT_imem__req__rdy, next_imem_rdy);
            core.writeU64(SLOT_dmem__req__rdy, next_dmem_rdy);
            core.evalComb();
        }

        if (__builtin_expect(bus.poweroff_requested, 0)) {
            if (!stop_on_text.empty() && bus.uart.tx_log.find(stop_on_text) != std::string::npos) {
                stopped_on_text = true;
            }
            ++cycle;
            break;
        }

        // Match Python runner.py polling cadence & phase: ((cycle + 1) & 0xFF) == 0
        if (((cycle + 1ULL) & 0xFFULL) == 0) {
            if (!stdin_injected && bus.uart.tx_log.find(stdin_trigger) != std::string::npos) {
                for (char c : stdin_str) bus.uart.rx_fifo.push_back(static_cast<uint8_t>(c));
                bus.plic.setIrqLevel(UART_IRQ_ID, bus.uart.irqLevel());
                stdin_injected = true;
            }
            if (!stop_on_text.empty() && bus.uart.tx_log.find(stop_on_text) != std::string::npos) {
                stopped_on_text = true;
                ++cycle;
                break;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    uint64_t instret = core.readU64(SLOT_minstret_out);
    uint64_t final_pc = core.readU64(SLOT_pc_out);
    uint64_t final_priv = core.readU64(SLOT_priv_out);

    if (print_stats) {
        std::fprintf(
            stderr,
            "\n[sim_cpp_standalone] cycles=%llu instret=%llu elapsed=%.3fs "
            "speed=%.2f Mcycles/s (%.2f MIPS) pc=0x%016llx priv=%llu "
            "poweroff=%d exit_code=%d stop_match=%d\n",
            static_cast<unsigned long long>(cycle),
            static_cast<unsigned long long>(instret),
            elapsed,
            (elapsed > 0.0 ? (cycle / elapsed / 1e6) : 0.0),
            (elapsed > 0.0 ? (instret / elapsed / 1e6) : 0.0),
            static_cast<unsigned long long>(final_pc),
            static_cast<unsigned long long>(final_priv),
            bus.poweroff_requested ? 1 : 0,
            bus.exit_code,
            stopped_on_text ? 1 : 0
        );
    }

    return bus.poweroff_requested ? bus.exit_code : 0;
}
