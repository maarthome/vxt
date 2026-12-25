// SPDX-License-Identifier: GPL-3.0-only
// C ABI over gearmulator's esp::Dispatcher (source/ronaldo/custom_chips/esp), the native ESP
// engine. Used by the safe Rust wrapper in src/lib.rs. Upstream commit:
// 39caafa2c8ff1681d312a2991a919d8f35aa91ab.
#ifndef ESP_NATIVE_SHIM_H
#define ESP_NATIVE_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EspNativeChip EspNativeChip;

// Receive-input provider: called once per operand slot, returns the 24-bit sample.
typedef int32_t (*EspNativeReceiveFn)(void* ctx, uint8_t operand);

// lg2_eram is 0, 17, 18 or 19. engine: 0 = interpreter, 1 = native (JIT kernels).
// background_compile: 0 compiles on the calling thread (deterministic), 1 on a worker thread.
// Returns NULL for an unsupported ERAM size.
EspNativeChip* esp_native_create(uint32_t lg2_eram, int engine, int background_compile);
void esp_native_destroy(EspNativeChip* chip);
void esp_native_reset(EspNativeChip* chip);

void esp_native_host_write(EspNativeChip* chip, uint32_t address, uint8_t value);
uint8_t esp_native_host_read(const EspNativeChip* chip, uint32_t address);
uint32_t esp_native_read_host_reg(const EspNativeChip* chip);
void esp_native_write_pmem(EspNativeChip* chip, uint16_t byte_address, uint8_t value);
void esp_native_write_pmem32(EspNativeChip* chip, uint16_t word_index, uint32_t value);
uint8_t esp_native_config(const EspNativeChip* chip, uint32_t index);

void esp_native_set_external_clock(EspNativeChip* chip, int present);
void esp_native_set_dint_frame_cycles(EspNativeChip* chip, uint32_t cycles);
void esp_native_set_eram_compression(EspNativeChip* chip, int compress);
void esp_native_set_inhibit_fast_path(EspNativeChip* chip, int enable);
void esp_native_set_receive(EspNativeChip* chip, EspNativeReceiveFn fn, void* ctx);
void esp_native_clear_receive(EspNativeChip* chip);

void esp_native_write_gram(EspNativeChip* chip, int32_t value, uint8_t offset);
int32_t esp_native_read_gram(const EspNativeChip* chip, uint8_t offset);
void esp_native_write_iram(EspNativeChip* chip, uint32_t core, int32_t value, uint8_t offset);
int32_t esp_native_read_iram(const EspNativeChip* chip, uint32_t core, uint8_t offset);

// One frame: runProgram(clocks) then sync(), as the board does.
void esp_native_run_program(EspNativeChip* chip, uint32_t clocks);
void esp_native_sync(EspNativeChip* chip);
// Combined audio frame: runProgram(clocks), read 8 DAC taps (0xa0..0xae) and 8 DMA return taps
// (0x90..0x9e) shifted left by 8, write 8 inputs (0x20..0x2e, shifted right by 8; zeros if null)
// and optional 2 ext inputs (0x10..0x12, shifted right by 8), sync(), and drain/count DINT edges.
void esp_native_run_audio_frame(
    EspNativeChip* chip,
    uint32_t clocks,
    const int32_t in_words[8],
    const int32_t ext_in[2],
    int32_t dac_outs[8],
    int32_t dma_outs[8],
    uint64_t* out_edges,
    uint64_t* out_falls);

// The same for `frames` frames in a row: 8 inputs, 8 DAC taps and 8 DMA return taps each, and 2 ext
// inputs each (or null); the DINT edges are totals.
void esp_native_run_audio_frames(
    EspNativeChip* chip,
    uint32_t frames,
    uint32_t clocks,
    const int32_t* in_words,
    const int32_t* ext_in,
    int32_t* dac_outs,
    int32_t* dma_outs,
    uint64_t* out_edges,
    uint64_t* out_falls);

uint8_t esp_native_read_dint(const EspNativeChip* chip);
uint32_t esp_native_dint_edge_count(const EspNativeChip* chip);
// out[0..3] = cycle, before, after of edge i.
void esp_native_dint_edge(const EspNativeChip* chip, uint32_t i, uint32_t out[3]);
void esp_native_drain_dint_edges(EspNativeChip* chip);
uint64_t esp_native_inhibited_frames(const EspNativeChip* chip);

// out[0..5] = interpreted, native, compiles, adopted, failed; out[5..9] = second-tier frames, compiles,
// and the code bytes and assumed constants of its last kernel.
void esp_native_stats(const EspNativeChip* chip, uint64_t out[9]);

// Full state dump in the text format of the reference harness (esp_ref.cpp dumpState).
// Writes up to cap bytes into buf and returns the full length; call again with a larger
// buffer when the return value exceeds cap.
size_t esp_native_dump_state(const EspNativeChip* chip, uint32_t frame, uint32_t clocks, char* buf, size_t cap);

// Chip-state image, layout version 1 (esp-dsp/src/image.rs). Returns the full image size, or
// (size_t)-1 when the chip holds more than eight DINT edges. Writes min(size, cap) bytes into buf
// when buf is non-null; call again with a larger buffer when the return value exceeds cap.
size_t esp_native_export_image(const EspNativeChip* chip, uint8_t* buf, size_t cap);
// Replaces the chip state with an image. Returns 0 on success, 1 for a bad version, 2 for an
// ERAM size other than the chip's, 3 for a zero length or a header shorter than 8 bytes, and
// 4 for a length that does not match the layout or more than eight DINT edges.
int esp_native_import_image(EspNativeChip* chip, const uint8_t* buf, size_t len);

/* Kernel gate verdict of the last frame that was decided: the probe's counts and the rule's outcome. */
size_t esp_native_gate_report(const EspNativeChip* chip, char* buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif
