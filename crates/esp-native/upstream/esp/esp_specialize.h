#pragma once

// esp-native: not part of upstream.
//
// Second-tier kernels. The kernels of esp_jit_emitter.h read every coefficient, shift and delay
// address from live tables, so a host write to any of them needs no compile. While a sound plays,
// firmware rarely writes any: a third of the products of a typical program have a zero coefficient,
// another third a power of two. This compiler takes the words as constants (except those the host
// has just been writing, which stay live), executes one frame symbolically into a list of SSA
// values, and emits what is left. What goes:
//  - products with zero coefficients and everything that only fed them;
//  - the delay memory controller's bookkeeping: modes, cycles, addresses and latches are values
//    here, and only those a frame leaves behind are stored, once;
//  - wraps and clamps of values whose range shows they cannot overflow;
//  - state that is the same constant at every frame start (Assumptions): the effects a patch does
//    not use compute zeros from zeros.
// The result leaves exactly the state the other engines leave (tests/cross_engine.rs).
//
// A program this cannot take (data-dependent branches, GRAM stalls, other delay memory formats) keeps
// its first-tier kernel; compile() returns nullptr.

#include "esp_core_program.h"
#include "esp_interpreter.h"
#include "esp_jit.h"

#include "custom_chips/jitCompileWorker.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace esp
{
	// The board's audio of a run of frames: per frame 8 input words and maybe 2 external ones, 24-bit
	// samples in the high bits, and 8 words each for the converters and for the DMA.
	struct AudioFrames
	{
		static constexpr unsigned kInputs = 8, kExternal = 2, kOutputs = 8;
		const int32_t* in;
		const int32_t* external;	// or null
		int32_t* dac;
		int32_t* dma;

		static constexpr uint8_t input(unsigned i) { return uint8_t(0x20 + i * 2); }
		static constexpr uint8_t externalInput(unsigned i) { return uint8_t(0x10 + i * 2); }
		// `gram` is the ring at the frame's position.
		void readOutputs(const int32_t* gram, uint32_t frame) const
		{
			for (unsigned i = 0; i < kOutputs; ++i)
			{
				dac[kOutputs * frame + i] = int32_t(uint32_t(gram[0xa0 + i * 2]) << 8);
				dma[kOutputs * frame + i] = int32_t(uint32_t(gram[0x90 + i * 2]) << 8);
			}
		}
	};
}

#if CHIPS_JIT_X86_64
#include <asmjit/x86.h>

namespace esp
{
	// What a second-tier kernel is given per call.
	struct SpecFrame
	{
		void* runtime;			// Runtime<N>*
		int32_t* ring;			// core 0's IRAM at the frame's position; the other rings follow at fixed distances
		int32_t* eramMemory;
		int64_t tail[2][5];		// the host-tail words as coefficients x 2^(7-shift), zero when there is no host tail
	};
	using SpecFn = void (*)(SpecFrame*);

	// The 32-bit (or narrower) places of the runtime image a program reads or writes, numbered:
	// the three rings by operand, then the scalar state.
	template <int N>
	struct SpecSlots
	{
		using R = Runtime<N>;
		using E = EramRuntime<N>;
		static constexpr unsigned Iram = 0, Gram = 512, Rings = 768;
		enum Core : unsigned { AccA, HistA, HeadA = HistA + 3, AccB, HistB, HeadB = HistB + 3, Pc, JumpAt, JumpTo, LastInput,
			LastTransform, LastMul30, SkipPos, SkipNeg, PredReady, PredValues, CmpPending, CmpNegative, DintPin, Irq1Sign, CoreCount };
		static constexpr unsigned Core0 = Rings, Shared = Core0 + 2 * CoreCount;
		enum Rest : unsigned { MulCoef = Shared, Mailbox = MulCoef + 8, ReadLatch, WriteLatch, VarOffset, Pos, EffAddr, ImmNext,
			HighOffset, VarNext, WriteNext, LowAddr, RawNext, ModeCurrent, ModeNext, ActiveCurrent, ActiveNext, ShortCurrent,
			ShortNext, Deferred, Count };

		struct Info
		{
			uint32_t offset = 0;
			uint8_t size = 4;
			bool constant = true;	// may be assumed constant between frames
			int64_t lo = std::numeric_limits<int32_t>::min(), hi = std::numeric_limits<int32_t>::max();
		};
		std::array<Info, Count> info;

		static constexpr unsigned core(unsigned c, unsigned field) { return Core0 + c * CoreCount + field; }
		static constexpr bool isRing(unsigned slot) { return slot < Rings; }

		SpecSlots()
		{
			const auto set = [&](unsigned slot, size_t offset, unsigned size, unsigned bits, bool isSigned)
			{
				Info& i = info[slot];
				i.offset = uint32_t(offset);
				i.size = uint8_t(size);
				if (bits < 32)
				{
					i.lo = isSigned ? -(int64_t(1) << (bits - 1)) : 0;
					i.hi = (int64_t(1) << (isSigned ? bits - 1 : bits)) - 1;
				}
			};
			// Ring offsets are from SpecFrame::ring.
			for (unsigned m = 0; m < 256; ++m)
			{
				for (unsigned c = 0; c < 2; ++c)
					set(Iram + c * 256 + m, c * sizeof(CoreRuntime) + offsetof(CoreRuntime, iram) + m * 4, 4, 24, true);
				set(Gram + m, offsetof(R, gram) - offsetof(R, core) + m * 4, 4, 24, true);
			}
			for (unsigned c = 0; c < 2; ++c)
			{
				const size_t base = offsetof(R, core) + c * sizeof(CoreRuntime);
				const auto coreSlot = [&](unsigned field, size_t offset, unsigned size, unsigned bits, bool isSigned)
				{ set(core(c, field), base + offset, size, bits, isSigned); };
				for (unsigned b = 0; b < 2; ++b)
				{
					const size_t acc = b ? offsetof(CoreRuntime, accB) : offsetof(CoreRuntime, accA);
					coreSlot(b ? AccB : AccA, acc + offsetof(Accumulator, acc), 4, 30, true);
					for (unsigned k = 0; k < 3; ++k)
						coreSlot((b ? HistB : HistA) + k, acc + offsetof(Accumulator, hist) + k * 4, 4, 30, true);
					coreSlot(b ? HeadB : HeadA, acc + offsetof(Accumulator, head), 4, 32, true);
				}
				coreSlot(Pc, offsetof(CoreRuntime, pc), 4, 32, true);
				coreSlot(JumpAt, offsetof(CoreRuntime, pcjumpat), 4, 32, true);
				coreSlot(JumpTo, offsetof(CoreRuntime, pcjumpto), 4, 32, true);
				coreSlot(LastInput, offsetof(CoreRuntime, lastMulInputA), 4, 24, true);
				coreSlot(LastTransform, offsetof(CoreRuntime, lastCoefficientTransform), 1, 8, false);
				coreSlot(LastMul30, offsetof(CoreRuntime, lastMul30), 1, 8, false);
				coreSlot(SkipPos, offsetof(CoreRuntime, skipfieldPos), 2, 16, false);
				coreSlot(SkipNeg, offsetof(CoreRuntime, skipfieldNeg), 2, 16, false);
				coreSlot(PredReady, offsetof(CoreRuntime, predicateReady), 1, 8, false);
				coreSlot(PredValues, offsetof(CoreRuntime, predicateValues), 1, 8, false);
				coreSlot(CmpPending, offsetof(CoreRuntime, comparePending), 1, 8, false);
				coreSlot(CmpNegative, offsetof(CoreRuntime, compareNegative), 1, 1, false);
				coreSlot(DintPin, offsetof(CoreRuntime, dintPin), 1, 8, false);
				coreSlot(Irq1Sign, offsetof(CoreRuntime, irq1Sign), 1, 8, false);
				info[core(c, Pc)].constant = false;	// sync() rewinds it
			}
			for (unsigned i = 0; i < 8; ++i)
				set(MulCoef + i, offsetof(R, mulcoeffs) + i * 4, 4, 24, true);
			set(Mailbox, offsetof(R, mailbox), 4, 32, true);
			info[Mailbox].constant = false;	// host reads replace it
			const auto eram = [&](unsigned slot, size_t offset, unsigned size, unsigned bits, bool isSigned)
			{ set(slot, offsetof(R, eram) + offset, size, bits, isSigned); };
			eram(ReadLatch, offsetof(E, readLatch), 4, 24, true);
			eram(WriteLatch, offsetof(E, writeLatch), 4, 24, true);
			eram(VarOffset, offsetof(E, varOffset), 4, 30, true);
			eram(Pos, offsetof(E, pos), 4, 19, false);
			info[Pos].constant = false;	// tickSample() moves it
			eram(EffAddr, offsetof(E, effectiveAddr), 4, 19, false);
			eram(ImmNext, offsetof(E, immOffsetAccNext), 4, 20, false);
			eram(HighOffset, offsetof(E, highOffset), 4, 9, false);
			eram(VarNext, offsetof(E, varOffsetNext), 4, 18, false);
			eram(WriteNext, offsetof(E, writeLatchNext), 4, 24, true);
			eram(LowAddr, offsetof(E, lowEffectiveAddr), 4, 19, false);
			eram(RawNext, offsetof(E, readRawNext), 4, 32, true);
			eram(ModeCurrent, offsetof(E, modeCurrent), 1, 8, false);
			eram(ModeNext, offsetof(E, modeNext), 1, 8, false);
			eram(ActiveCurrent, offsetof(E, activeCurrent), 1, 8, false);
			eram(ActiveNext, offsetof(E, activeNext), 1, 8, false);
			eram(ShortCurrent, offsetof(E, shortCurrent), 1, 8, false);
			eram(ShortNext, offsetof(E, shortNext), 1, 8, false);
			eram(Deferred, offsetof(E, deferredCommand), 1, 8, false);
		}
		static const SpecSlots& get()
		{
			static const SpecSlots slots;
			return slots;
		}

		// The slot's value in a runtime image between frames.
		int32_t read(const R& rt, unsigned slot) const
		{
			const auto* base = isRing(slot) ? reinterpret_cast<const uint8_t*>(rt.core[0].iram + rt.core[0].iramPos)
											: reinterpret_cast<const uint8_t*>(&rt);
			const Info& i = info[slot];
			if (i.size == 1)
				return base[i.offset];
			if (i.size == 2)
			{
				uint16_t v;
				std::memcpy(&v, base + i.offset, 2);
				return v;
			}
			int32_t v;
			std::memcpy(&v, base + i.offset, 4);
			return v;
		}
		bool inRange(unsigned slot, int32_t value) const
		{
			if (slot == HighOffset && (value & 0xff))
				return false;	// one bit of a command word: 0 or 0x100
			return value >= info[slot].lo && value <= info[slot].hi;
		}
	};

	// What the board does to GRAM between two frames, by the operand it has in the next frame.
	struct SpecInputs
	{
		std::bitset<IRAM_SIZE> written;		// before the last frame
		std::bitset<IRAM_SIZE> varies;		// written with more than one value
		std::array<int32_t, IRAM_SIZE> value = {};
	};

	template <int N>
	struct SpecRequest
	{
		ProgramSnapshot program;
		std::bitset<PRAM_WORDS> live[2];			// words the host keeps writing: read at run time
		const int16_t* coef16[2] = {};				// where to read them: the chip's own tables
		const uint32_t* eramImm = nullptr;
		SpecInputs inputs;
		std::array<int32_t, SpecSlots<N>::Count> state;	// at a frame start; candidates for Assumptions
		uint32_t clocks = 0;
	};

	struct SpecAssumption
	{
		uint16_t slot;
		int32_t value;
	};

	template <int N>
	class Specializer
	{
		using Slots = SpecSlots<N>;
		using E = EramRuntime<N>;
		using Core = typename Slots::Core;
		using Step = CoreProgram::EramStep;
		static constexpr int64_t kMin = std::numeric_limits<int32_t>::min(), kMax = std::numeric_limits<int32_t>::max();

		struct Unsupported {};

		enum class Kind : uint8_t
		{
			Const, Slot,		// imm: value / slot number
			Add, Sub, Mul, And, Or, Xor,
			Shl, Sar, Shr,		// by imm
			Extend,				// sign-extend the low imm bits
			Saturate,			// to signed 24 bits
			LoadEram,			// a: masked address
			LiveProduct,		// (a * *(int16_t*)imm) >> 7
			LiveWord,			// *(uint32_t*)imm
			TailProduct,		// (a * SpecFrame::tail[imm]) >> 7
		};
		struct Node
		{
			Kind kind;
			int a = -1, b = -1;
			int64_t imm = 0;
			int64_t lo = kMin, hi = kMax;
		};
		struct Item
		{
			enum What : uint8_t { Value, Store, StoreEram } what;
			int value = -1;		// the node to compute, or the one to store
			int where = -1;		// slot or address node
			bool dead = false;
		};
		struct CycleValue
		{
			bool set = false;
			int64_t offset = 0;	// from the cycle at the frame start
		};

		// The node of each operation on the same operands, in one open-addressed array: a compile looks up
		// some hundred thousand of them.
		class KnownNodes
		{
			struct Entry
			{
				int64_t imm = 0;
				int a = 0, b = 0, id = -1;	// -1: free
				Kind kind{};
			};
			std::vector<Entry> m_entries = std::vector<Entry>(4096);
			size_t m_count = 0;

			Entry& slot(Kind kind, int a, int b, int64_t imm)
			{
				uint64_t h = (uint64_t(uint32_t(a)) << 32 | uint32_t(b)) * 0x9e3779b97f4a7c15ull;
				h = (h ^ (h >> 32) ^ uint64_t(imm) ^ uint64_t(kind) << 56) * 0xd6e8feb86659fd93ull;
				size_t i = size_t(h >> 32);
				for (;; ++i)
				{
					Entry& e = m_entries[i & (m_entries.size() - 1)];
					if (e.id < 0 || (e.a == a && e.b == b && e.imm == imm && e.kind == kind))
						return e;
				}
			}

		public:
			// The node known for the operation; `id`, noted for it now, if there was none.
			int findOrAdd(Kind kind, int a, int b, int64_t imm, int id)
			{
				Entry& e = slot(kind, a, b, imm);
				if (e.id >= 0)
					return e.id;
				e = {imm, a, b, id, kind};
				if (++m_count * 2 > m_entries.size())
				{
					std::vector<Entry> old(m_entries.size() * 2);
					old.swap(m_entries);
					for (const Entry& o : old)
						if (o.id >= 0)
							slot(o.kind, o.a, o.b, o.imm) = o;
				}
				return id;
			}
			void clear()
			{
				std::fill(m_entries.begin(), m_entries.end(), Entry{});
				m_count = 0;
			}
		};

		const SpecRequest<N>& request;
		const ProgramSnapshot& program;
		const Slots& slots = Slots::get();
		const CoreProgram (&graphs)[2];

		std::array<std::optional<int32_t>, Slots::Count> assumed;
		std::vector<Node> nodes;
		std::vector<Item> items;
		KnownNodes known;
		std::array<int, Slots::Count> current;
		std::array<int, Slots::Count> storeItem;	// the pending store of each slot
		std::map<int, int> eramKnown;				// address node -> value
		std::map<int, int> eramStore;				// address node -> store item nothing has read around
		int64_t cycle = 0;
		CycleValue startNext, startCurrent, commitCycle, nextCommand;

		// Values.

		int raw(const Node& n)
		{
			nodes.push_back(n);
			items.push_back({Item::Value, int(nodes.size()) - 1});
			return int(nodes.size()) - 1;
		}
		int make(Kind kind, int a, int b, int64_t imm, int64_t lo, int64_t hi)
		{
			if (lo < kMin || hi > kMax)
				lo = kMin, hi = kMax;	// may wrap
			const int next = int(nodes.size());
			const int id = known.findOrAdd(kind, a, b, imm, next);
			return id == next ? raw({kind, a, b, imm, lo, hi}) : id;
		}
		int constant(int32_t v) { return make(Kind::Const, -1, -1, v, v, v); }
		bool isConst(int v) const { return nodes[v].kind == Kind::Const; }
		int32_t valueOf(int v) const { return int32_t(nodes[v].imm); }
		int64_t lo(int v) const { return nodes[v].lo; }
		int64_t hi(int v) const { return nodes[v].hi; }
		bool within(int v, unsigned bits) const { return lo(v) >= -(int64_t(1) << (bits - 1)) && hi(v) < (int64_t(1) << (bits - 1)); }

		int add(int a, int b)
		{
			if (isConst(a))
				std::swap(a, b);
			if (isConst(b))
			{
				if (isConst(a))
					return constant(int32_t(uint32_t(valueOf(a)) + uint32_t(valueOf(b))));
				if (valueOf(b) == 0)
					return a;
				if (nodes[a].kind == Kind::Add && isConst(nodes[a].b))
				{
					const int inner = nodes[a].a;
					return add(inner, constant(int32_t(uint32_t(valueOf(nodes[a].b)) + uint32_t(valueOf(b)))));
				}
			}
			else if (a == b)
				return shl(a, 1);
			else if (a > b)
				std::swap(a, b);
			return make(Kind::Add, a, b, 0, lo(a) + lo(b), hi(a) + hi(b));
		}
		int sub(int a, int b)
		{
			if (isConst(b))
				return add(a, constant(int32_t(0u - uint32_t(valueOf(b)))));
			if (a == b)
				return constant(0);
			return make(Kind::Sub, a, b, 0, lo(a) - hi(b), hi(a) - lo(b));
		}
		int shl(int a, unsigned k)
		{
			if (!k)
				return a;
			if (isConst(a))
				return constant(int32_t(uint32_t(valueOf(a)) << k));
			return make(Kind::Shl, a, -1, k, lo(a) * (int64_t(1) << k), hi(a) * (int64_t(1) << k));
		}
		int sar(int a, unsigned k)
		{
			if (!k)
				return a;
			if (nodes[a].kind == Kind::Sar)
			{
				k = std::min(31u, k + unsigned(nodes[a].imm));
				a = nodes[a].a;
			}
			if (lo(a) >> k == hi(a) >> k)
				return constant(int32_t(lo(a) >> k));
			return make(Kind::Sar, a, -1, k, lo(a) >> k, hi(a) >> k);
		}
		int shr(int a, unsigned k)
		{
			if (lo(a) >= 0)
				return sar(a, k);
			return make(Kind::Shr, a, -1, k, 0, int64_t(0xffffffffu >> k));
		}
		int bitAnd(int a, uint32_t mask)
		{
			if (isConst(a))
				return constant(int32_t(uint32_t(valueOf(a)) & mask));
			if (!mask)
				return constant(0);
			if (mask == ~0u || (lo(a) >= 0 && (mask & (mask + 1)) == 0 && hi(a) <= int64_t(mask)))
				return a;
			const Node n = nodes[a];
			if (n.kind == Kind::And && isConst(n.b))
				return bitAnd(n.a, mask & uint32_t(valueOf(n.b)));
			if (n.kind == Kind::Extend && (mask >> n.imm) == 0)
				return bitAnd(n.a, mask);
			if (n.kind == Kind::Or)
			{
				// The two halves of a sample: keep the one the mask selects.
				const int l = bitAnd(n.a, mask), r = bitAnd(n.b, mask);
				if (isConst(l) || isConst(r))
					return bitOr(l, r);
			}
			const bool positive = !(mask >> 31);
			return make(Kind::And, a, constant(int32_t(mask)), 0, positive ? 0 : kMin, positive ? int64_t(mask) : kMax);
		}
		int bitAnd2(int a, int b)
		{
			if (isConst(b))
				return bitAnd(a, uint32_t(valueOf(b)));
			if (isConst(a))
				return bitAnd(b, uint32_t(valueOf(a)));
			if (a == b)
				return a;
			if (a > b)
				std::swap(a, b);
			return make(Kind::And, a, b, 0, lo(a) >= 0 || lo(b) >= 0 ? 0 : kMin, lo(a) >= 0 ? hi(a) : lo(b) >= 0 ? hi(b) : kMax);
		}
		static int64_t fill(int64_t v)
		{
			for (unsigned s = 1; s < 32; s *= 2)
				v |= v >> s;
			return v;
		}
		int bitOr(int a, int b)
		{
			if (isConst(a))
				std::swap(a, b);
			if (isConst(b))
			{
				if (isConst(a))
					return constant(valueOf(a) | valueOf(b));
				if (!valueOf(b))
					return a;
			}
			if (a == b)
				return a;
			const Node na = nodes[a], nb = nodes[b];
			if (na.kind == Kind::And && nb.kind == Kind::And && na.a == nb.a && isConst(na.b) && isConst(nb.b))
				return bitAnd(na.a, uint32_t(valueOf(na.b) | valueOf(nb.b)));
			if (!isConst(b) && a > b)
				std::swap(a, b);
			const bool positive = lo(a) >= 0 && lo(b) >= 0;
			return make(Kind::Or, a, b, 0, positive ? 0 : kMin, positive ? fill(hi(a) | hi(b)) : kMax);
		}
		int bitXor(int a, int b)
		{
			if (isConst(a))
				std::swap(a, b);
			if (isConst(b))
			{
				if (isConst(a))
					return constant(valueOf(a) ^ valueOf(b));
				if (!valueOf(b))
					return a;
				if (valueOf(b) == -1)
					return make(Kind::Xor, a, b, 0, -hi(a) - 1, -lo(a) - 1);
			}
			if (a == b)
				return constant(0);
			return make(Kind::Xor, a, b, 0, kMin, kMax);
		}
		int invert(int a) { return bitXor(a, constant(-1)); }
		int extend(int a, unsigned bits)
		{
			if (isConst(a))
				return constant(int32_t(uint32_t(valueOf(a)) << (32 - bits)) >> (32 - bits));
			if (within(a, bits))
				return a;
			const Node n = nodes[a];
			if (n.kind == Kind::And && isConst(n.b) && bits < 32)
			{
				const uint32_t low = (1u << bits) - 1;
				if ((uint32_t(valueOf(n.b)) & low) == low)
					return extend(n.a, bits);
			}
			return make(Kind::Extend, a, -1, bits, -(int64_t(1) << (bits - 1)), (int64_t(1) << (bits - 1)) - 1);
		}
		int saturate(int a)
		{
			constexpr int64_t low = -0x800000, high = 0x7fffff;
			if (isConst(a))
				return constant(int32_t(std::clamp<int64_t>(valueOf(a), low, high)));
			if (within(a, 24))
				return a;
			return make(Kind::Saturate, a, -1, 0, std::clamp(lo(a), low, high), std::clamp(hi(a), low, high));
		}
		int multiply(int a, int b)
		{
			const int64_t p[4] = {lo(a) * lo(b), lo(a) * hi(b), hi(a) * lo(b), hi(a) * hi(b)};
			return make(Kind::Mul, a, b, 0, *std::min_element(p, p + 4), *std::max_element(p, p + 4));
		}
		// (a * c) >> shift for a 24-bit a and an 8-bit c: the product fits 32 bits.
		int product(int a, int32_t c, unsigned shift)
		{
			if (!c)
				return constant(0);
			if (isConst(a))
				return constant(int32_t((int64_t(valueOf(a)) * c) >> shift));
			while (!(c & 1) && shift)
			{
				c /= 2;
				--shift;
			}
			int p;
			const int32_t magnitude = c < 0 ? -c : c;
			if (!(magnitude & (magnitude - 1)))
			{
				unsigned k = 0;
				while ((1 << k) != magnitude)
					++k;
				p = shl(a, k);
				if (c < 0)
					p = sub(constant(0), p);
			}
			else
				p = multiply(a, constant(c));
			return sar(p, shift);
		}
		// (v ^ ~sign(v)) or (v ^ sign(v)), as the fold stores need it
		int signMask(int v) { return sar(v, 31); }

		// State.

		int get(unsigned slot)
		{
			int& v = current[slot];
			if (v < 0)
			{
				if (assumed[slot])
					v = constant(*assumed[slot]);
				else
					v = make(Kind::Slot, -1, -1, slot, slots.info[slot].lo, slots.info[slot].hi);
			}
			return v;
		}
		void set(unsigned slot, int v)
		{
			if (lo(v) < slots.info[slot].lo || hi(v) > slots.info[slot].hi)
				throw Unsupported();
			current[slot] = v;
			if (storeItem[slot] >= 0)
				items[storeItem[slot]].dead = true;
			storeItem[slot] = int(items.size());
			items.push_back({Item::Store, v, int(slot)});
		}
		void setConst(unsigned slot, int32_t v) { set(slot, constant(v)); }

		// Delay memory. Two addresses are apart when they are the same value plus different constants
		// (the memory size is a power of two); anything else may alias.
		bool apart(int x, int y) const
		{
			if (isConst(x) && isConst(y))
				return valueOf(x) != valueOf(y);
			const auto split = [&](int v, int& base, uint32_t& offset)
			{
				const Node& n = nodes[v];
				if (n.kind != Kind::And || !isConst(n.b) || uint32_t(valueOf(n.b)) != E::mask)
					return false;
				base = n.a;
				offset = 0;
				if (nodes[base].kind == Kind::Add && isConst(nodes[base].b))
				{
					offset = uint32_t(valueOf(nodes[base].b));
					base = nodes[base].a;
				}
				return true;
			};
			int bx = -1, by = -1;
			uint32_t ox = 0, oy = 0;
			// The position itself is in range and needs no mask.
			if (!split(x, bx, ox))
				bx = x;
			if (!split(y, by, oy))
				by = y;
			return bx == by && ((ox ^ oy) & E::mask) != 0;
		}
		int eramRead(int address)
		{
			address = bitAnd(address, E::mask);
			const auto found = eramKnown.find(address);
			if (found != eramKnown.end())
				return found->second;
			for (auto it = eramStore.begin(); it != eramStore.end();)
				it = apart(it->first, address) ? std::next(it) : eramStore.erase(it);
			const int v = raw({Kind::LoadEram, address});
			eramKnown.emplace(address, v);
			return v;
		}
		void eramWrite(int address, int value)
		{
			address = bitAnd(address, E::mask);
			for (auto it = eramKnown.begin(); it != eramKnown.end();)
				it = it->first == address || apart(it->first, address) ? std::next(it) : eramKnown.erase(it);
			for (auto it = eramStore.begin(); it != eramStore.end();)
			{
				if (it->first == address)
					items[it->second].dead = true;
				it = it->first != address ? std::next(it) : eramStore.erase(it);
			}
			eramKnown[address] = value;
			eramStore[address] = int(items.size());
			items.push_back({Item::StoreEram, value, address});
		}
		// One 12-bit half of a sample.
		void eramWriteHalf(int address, int sample, bool high)
		{
			const int old = eramRead(address);
			eramWrite(address, halves(high ? sample : old, high ? old : sample));
		}
		int halves(int high, int low) { return extend(bitOr(bitAnd(high, 0xfff000), bitAnd(low, 0xfff)), 24); }

		int field(unsigned pc)
		{
			if (pc >= PRAM_SIZE)
				return constant(0);
			if (request.live[1][pc])
				throw Unsupported();
			return constant(int32_t((program.words[1][pc] >> 23) & 31));
		}
		void eramImmediate(const CoreProgram::Controller& state)
		{
			if (!state.immediateKnown)
				return;
			if (state.immediateTable >= 0)
			{
				const unsigned table = unsigned(state.immediateTable);
				bool live = false;
				uint32_t imm = 0;
				for (unsigned k = 1; k <= 4; ++k)
					if (table + k < NORMAL_DECODE_END)
					{
						live |= request.live[1][table + k];
						imm |= ((program.words[1][table + k] >> 23) & 31) << (5 * (k - 1));
					}
				set(Slots::ImmNext, live ? bitAnd(make(Kind::LiveWord, -1, -1, int64_t(reinterpret_cast<intptr_t>(request.eramImm + table)), 0, 0xfffff), state.immediateMask)
										 : constant(int32_t(imm & state.immediateMask)));
				return;
			}
			int v = constant(0);
			for (unsigned i = 0; i < 4; ++i)
				if (state.immediatePc[i] >= 0)
					v = bitOr(v, shl(field(unsigned(state.immediatePc[i])), i * 5));
			set(Slots::ImmNext, v);
		}
		void eramVariable(unsigned mask)
		{
			if (mask)
				set(Slots::VarNext, bitOr(bitAnd(shr(get(Slots::VarOffset), 12), mask), get(Slots::VarNext)));
		}
		void eramStep(const Step& step, unsigned pc)
		{
			if (step.extendedMask || step.addressExtendedMask || step.extendedFinish)
				throw Unsupported();
			const auto flag = [&](unsigned mask, unsigned slot, bool value)
			{
				if (step.publishFlags & mask)
					setConst(slot, value);
			};
			flag(Step::ActiveNext, Slots::ActiveNext, step.restart || !step.address);
			flag(Step::ActiveCurrent, Slots::ActiveCurrent, step.address);
			flag(Step::ShortNext, Slots::ShortNext, step.restart);
			flag(Step::ShortCurrent, Slots::ShortCurrent, step.before.shortNext);
			if (step.address)
				eramImmediate(step.before);
			const int command = step.start || step.defer || step.restart ? field(pc) : -1;
			if (step.start)
			{
				set(Slots::ModeNext, command);
				startNext = {true, cycle};
				nextCommand = {true, cycle + program.spacing};
				setConst(Slots::ImmNext, 0);
				setConst(Slots::VarNext, 0);
			}
			eramVariable(step.capture);
			if (step.defer)
				set(Slots::Deferred, command);
			if (step.low)
				eramLow(step);
			if (step.commit)
				eramCommit(step);
			if (step.address)
				eramAddress(step, command);
			eramVariable(step.captureAfter);
		}
		void eramLow(const Step& step)
		{
			if (step.before.currentMode == 0x10)
			{
				if (step.transfer && !step.before.shortCurrent)
					eramWriteHalf(get(Slots::LowAddr), get(Slots::WriteNext), false);
				set(Slots::ReadLatch, get(Slots::WriteLatch));
				return;
			}
			const int low = bitAnd(get(Slots::RawNext), 0xfff);
			set(Slots::ReadLatch, extend(bitOr(low, shl(low, 12)), 24));
		}
		void eramCommit(const Step& step)
		{
			if (!step.transfer)
				return;
			const int address = get(Slots::EffAddr);
			if (step.before.currentMode == 0x10)
			{
				const int latch = get(Slots::WriteLatch);
				eramWriteHalf(address, latch, true);
				set(Slots::ReadLatch, halves(latch, get(Slots::ReadLatch)));
				return;
			}
			set(Slots::ReadLatch, halves(eramRead(address), get(Slots::RawNext)));
		}
		void eramAddress(const Step& step, int command)
		{
			const bool write = step.before.nextMode == 0x10;
			set(Slots::ModeCurrent, get(Slots::ModeNext));
			if (!startNext.set)
				throw Unsupported();
			startCurrent = startNext;
			commitCycle = {true, startNext.offset + ERAM_COMMIT_STAGE};
			set(Slots::WriteNext, get(Slots::WriteLatch));
			const int previous = get(Slots::EffAddr), imm = get(Slots::ImmNext), pos = get(Slots::Pos);
			int address;
			if (step.before.nextMode == 0x18)
			{
				int positionMask = constant(0);
				for (unsigned bit = 0; bit < 20; bit += 5)
					positionMask = bitOr(positionMask, bitAnd(sub(constant(0), bitAnd(shr(imm, bit), 1)), 31u << bit));
				address = add(add(bitAnd2(pos, invert(positionMask)), get(Slots::VarNext)), bitAnd(shr(imm, 1), 1));
				set(Slots::HighOffset, bitAnd(imm, 0x100));
			}
			else
				address = add(pos, bitAnd(imm, 0x3ffff));
			address = bitAnd(add(address, shl(get(Slots::HighOffset), 10)), ERAM_MASK_FULL);
			set(Slots::EffAddr, address);
			const int low = step.transfer ? address : bitOr(bitAnd(previous, ERAM_MASK_FULL & ~0x1ffu), bitAnd(address, 0x1ff));
			set(Slots::LowAddr, low);
			set(Slots::RawNext, write ? get(Slots::WriteNext) : eramRead(low));
			set(Slots::ReadLatch, halves(get(Slots::ReadLatch), get(Slots::RawNext)));
			if (step.restart)
			{
				set(Slots::ModeNext, step.restartDeferred ? get(Slots::Deferred) : command);
				startNext = {true, cycle - (step.restartDeferred ? 1 : 0)};
				nextCommand = {true, startNext.offset + program.spacing};
				set(Slots::ImmNext, step.restartDeferred ? command : constant(0));
				setConst(Slots::VarNext, 0);
				setConst(Slots::Deferred, 0);
			}
		}

		// One core's frame.

		struct CoreState
		{
			int acc[2];
			int pipe[2][3];
			int last;
			std::array<int, 8> predicate;
		};
		int wrapped(int v) { return extend(v, 30); }
		int pipeline(const CoreState& s, bool b) { return wrapped(s.pipe[b][0]); }
		int signBit(int v) { return within(v, 30) ? shr(v, 31) : bitAnd(shr(v, 29), 1); }
		static void advance(CoreState& s)
		{
			for (unsigned b = 0; b < 2; ++b)
			{
				s.pipe[b][0] = s.pipe[b][1];
				s.pipe[b][1] = s.pipe[b][2];
				s.pipe[b][2] = s.acc[b];
			}
		}
		// The value a MUL30/DMAC coefficient index selects.
		int coefficient(unsigned index, unsigned transform)
		{
			const int v = index == 6 ? bitAnd(shl(get(Slots::VarOffset), 11), 0x7fffff) : get(Slots::MulCoef + (index == 7 ? 5 : index));
			if (transform == 8)
				return invert(v);
			if (transform != 16)
				return v;
			// ~(v & 7fffff), without its sign when v is not negative
			return bitAnd2(invert(bitAnd(v, 0x7fffff)), bitOr(signMask(v), constant(0x7fffff)));
		}
		void execute(unsigned c, const CoreProgram::Node& node, CoreState& s)
		{
			const Instr& in = program.instruction(c, node.pc);
			if (in.op == Op::Nop)
			{
				if (node.sample >= 0)
					s.predicate[unsigned(node.sample)] = signBit(s.acc[0]);
				return advance(s);
			}
			const unsigned iram = Slots::Iram + c * 256;
			const auto sat = [&](bool b) { return saturate(pipeline(s, b)); };
			int operand = -1;
			bool live = request.live[c][node.pc];
			int variable = -1;	// a coefficient known at run time only
			switch (in.op)
			{
			case Op::StoreSat: set(iram + in.mem, operand = sat(in.storeB)); break;
			case Op::GramRead: operand = get(Slots::Gram + in.mem); break;
			case Op::GramStoreReplace: set(Slots::Gram + in.mem, sat(in.storeB)); break;
			case Op::GramStoreAdd: set(Slots::Gram + in.mem, operand = sat(in.storeB)); break;
			case Op::Mul30:
			{
				const unsigned flags = uint8_t(in.coef);
				if (flags & 4)
				{
					operand = sat(in.accB);
					if ((flags & 0x1c) == 0x1c)
						operand = bitXor2(signMask(operand), 0x7fffff);
					set(iram + in.mem, operand);
				}
				variable = extend(sar(coefficient(flags >> 5, flags & 0x18), 16), 8);
				live = false;	// a MUL30's flags are structure
				break;
			}
			case Op::Special:
				if (!in.control)
					break;
				switch (in.sub)
				{
				case 0: case 1: case 2:
					if (program.conditionalBranches)
						throw Unsupported();
					break;
				case 4:
				case 5: set(Slots::core(c, in.sub == 4 ? Core::DintPin : Core::Irq1Sign), signBit(s.pipe[in.accB][0])); break;
				case 6:
					operand = sar(s.last, 7);
					if (node.state.lastMul30 < 0)
						throw Unsupported();
					if (node.state.lastMul30)
					{
						if (live)
							throw Unsupported();
						variable = bitAnd(sar(coefficient(uint8_t(in.coef) >> 5, unsigned(node.state.lastTransform)), 9), 0x7f);
					}
					break;
				case 7:
					if (c == 1)
						set(Slots::VarOffset, pipeline(s, in.accB));
					break;
				case 10: set(Slots::Mailbox, sat(in.accB)); break;
				case 11:
					if (c == 1)
						set(Slots::WriteLatch, sat(in.accB));
					break;
				case 12: case 13: case 14: case 15:
					operand = c == 1 ? get(Slots::ReadLatch) : constant(0);
					set(iram + (in.mem | 0xf0), operand);
					break;
				default: break;
				}
				break;
			case Op::StoreRaw: set(iram + in.mem, operand = extend(s.pipe[0][0], 24)); break;
			case Op::StoreRect:
				operand = sat(false);
				if (lo(operand) < 0)
					operand = setRange(bitAnd2(operand, invert(signMask(operand))), 0, 0x7fffff);
				set(iram + in.mem, operand);
				break;
			case Op::StoreFoldPos:
			case Op::StoreFoldNeg:
			{
				const int v = sat(false);
				set(iram + in.mem, v);
				const int sign = signMask(v);
				operand = bitAnd(bitXor(v, in.op == Op::StoreFoldPos ? invert(sign) : sign), 0x7fffff);
				break;
			}
			default: break;
			}
			if (operand < 0)
				operand = in.useConstant ? constant(in.constant) : get(iram + in.mem);
			if (in.op == Op::Invert)
				operand = bitAnd(invert(operand), 0x7fffff);
			const bool pos = node.predicate.pos & 1, neg = node.predicate.neg & 1;
			if (pos && neg)
				operand = constant(0);
			else if (pos || neg)
			{
				const int negative = node.predicate.govern >= 0 ? s.predicate[unsigned(node.predicate.govern)] : get(Slots::core(c, Core::CmpNegative));
				// Kept when the comparison was negative (pos) or was not (neg).
				const int mask = pos ? sub(constant(0), negative) : add(negative, constant(-1));
				const int64_t l = std::min<int64_t>(lo(operand), 0), h = std::max<int64_t>(hi(operand), 0);
				operand = setRange(bitAnd2(operand, mask), l, h);
			}
			s.last = operand;
			operand = extend(operand, 24);
			int p;
			if (live)
				p = isConst(operand) && !valueOf(operand)
					? operand
					: make(Kind::LiveProduct, operand, -1, int64_t(reinterpret_cast<intptr_t>(request.coef16[c] + node.pc)), -(int64_t(1) << 30), int64_t(1) << 30);
			else if (variable < 0)
				p = product(operand, in.coef, in.shift);
			else if (isConst(variable))
				p = product(operand, valueOf(variable), in.shift);
			else if (isConst(operand))
				p = valueOf(operand) ? sar(multiply(variable, operand), in.shift) : operand;
			else
				p = sar(multiply(operand, variable), in.shift);
			int& acc = s.acc[in.accB];
			acc = in.replace ? p : add(acc, p);
			if (node.sample >= 0)
				s.predicate[unsigned(node.sample)] = signBit(s.acc[0]);
			advance(s);
		}
		int bitXor2(int a, int32_t v) { return setRange(bitXor(a, constant(v)), -0x800000, 0x7fffff); }
		// The operations' own rules lose a range the caller can prove.
		int setRange(int v, int64_t l, int64_t h)
		{
			if (!isConst(v))
			{
				nodes[v].lo = std::max(nodes[v].lo, l);
				nodes[v].hi = std::min(nodes[v].hi, h);
			}
			return v;
		}

		void runCore(unsigned c)
		{
			const CoreProgram& graph = graphs[c];
			CoreState s;
			for (unsigned b = 0; b < 2; ++b)
			{
				s.acc[b] = get(Slots::core(c, b ? Core::AccB : Core::AccA));
				for (unsigned k = 0; k < 3; ++k)
					s.pipe[b][k] = get(Slots::core(c, (b ? Core::HistB : Core::HistA) + k));
			}
			s.last = get(Slots::core(c, Core::LastInput));
			s.predicate.fill(constant(0));
			unsigned at = 0;
			for (unsigned t = 0; t < graph.clocks; ++t)
			{
				const auto& node = graph.nodes[at];
				if (node.stall >= 0 || node.conditional)
					throw Unsupported();
				if (!node.idle)
				{
					const Instr& in = program.instruction(c, node.pc);
					if (in.coefWriteMask & (1 << c))
						set(Slots::MulCoef + in.coefIndex, saturate(pipeline(s, in.coefFromB)));
				}
				if (c == 1)
				{
					if (!node.eram.empty())
						eramStep(node.eram, node.idle ? PRAM_SIZE : node.state.pc);
					++cycle;
				}
				if (node.idle)
				{
					at = unsigned(node.next);
					continue;
				}
				execute(c, node, s);
				if (node.branch)
				{
					setConst(Slots::core(c, Core::JumpTo), int32_t(graph.nodes[node.taken].state.target));
					at = unsigned(node.taken);
				}
				else
					at = unsigned(node.next);
			}
			finishCore(c, graph.nodes[at], s);
		}
		// Slots 756..767 and the state a frame leaves (JitEmitter::emitTail).
		void finishCore(unsigned c, const CoreProgram::Node& node, CoreState& s)
		{
			CoreProgram::State state = node.state;
			setConst(Slots::core(c, Core::JumpAt), node.state.at);
			if (state.lastTransform >= 0)
				setConst(Slots::core(c, Core::LastTransform), state.lastTransform);
			for (const auto& step : node.tail)
			{
				const unsigned t = step.clock - NORMAL_DECODE_END;
				if (c == 1)
				{
					eramStep(step.eram, PRAM_SIZE);
					++cycle;
				}
				if (state.pc < PRAM_SIZE)
				{
					if (t < 2)
					{
						if (request.live[c][state.pc])
							throw Unsupported();
						const uint32_t word = program.words[c][state.pc];
						s.last = get(Slots::Iram + c * 256 + (t ? 255 : 0));
						s.acc[0] = add(s.acc[0], product(s.last, int8_t(word & 255), shiftAmount((word >> 8) & 3)));
					}
					else if (!(isConst(s.last) && !valueOf(s.last)))
						s.acc[0] = add(s.acc[0], make(Kind::TailProduct, s.last, -1, c * 5 + (t - 2) / 2, -(int64_t(1) << 30), int64_t(1) << 30));
				}
				if (state.predicate.pending >= 0)
					s.predicate[unsigned(state.predicate.pending)] = signBit(s.acc[0]);
				advance(s);
				state = step.after;
			}
			const auto put = [&](unsigned field, int v) { set(Slots::core(c, field), v); };
			put(Core::Pc, constant(int32_t(state.pc)));
			put(Core::LastMul30, constant(0));
			put(Core::LastInput, s.last);
			for (unsigned b = 0; b < 2; ++b)
			{
				put(b ? Core::AccB : Core::AccA, wrapped(s.acc[b]));
				put(b ? Core::HeadB : Core::HeadA, constant(int32_t(state.head)));
				for (unsigned k = 0; k < 3; ++k)
					put((b ? Core::HistB : Core::HistA) + (state.head + k) % 3, wrapped(s.pipe[b][k]));
			}
			if (c == 1)
			{
				eramImmediate(state.controller);
				eramVariable(state.controller.variableMask);
			}
			if (!graphs[c].hasCmp)
				return;
			const auto& p = state.predicate;
			put(Core::SkipPos, constant(int32_t(p.pos)));
			put(Core::SkipNeg, constant(int32_t(p.neg)));
			put(Core::CmpPending, constant(p.pending >= 0));
			int32_t ready = 0;
			int values = constant(0);
			for (unsigned k = 0; k < 3; ++k)
				if (p.ready[k] >= 0)
				{
					ready |= 1 << k;
					values = bitOr(values, shl(s.predicate[unsigned(p.ready[k])], k));
				}
			put(Core::PredValues, values);
			put(Core::PredReady, constant(ready));
			if (p.govern >= 0)
				put(Core::CmpNegative, s.predicate[unsigned(p.govern)]);
		}

		void build()
		{
			nodes.clear();
			items.clear();
			known.clear();
			eramKnown.clear();
			eramStore.clear();
			current.fill(-1);
			storeItem.fill(-1);
			cycle = 0;
			startNext = startCurrent = commitCycle = nextCommand = {};
			runCore(1);
			runCore(0);
		}

		// The constant a slot holds at the next frame start, if this frame determines it.
		std::optional<int32_t> next(unsigned slot) const
		{
			unsigned from = slot;
			if (Slots::isRing(slot))
			{
				if (slot >= Slots::Gram && request.inputs.written[slot - Slots::Gram])
				{
					if (request.inputs.varies[slot - Slots::Gram])
						return {};
					return request.inputs.value[slot - Slots::Gram];
				}
				from = (slot & ~255u) | ((slot - 1) & 255);	// the rings turn by one between frames
			}
			const int v = current[from];
			if (v < 0)
				return assumed[from];
			if (isConst(v))
				return valueOf(v);
			return {};
		}
		// The largest set of slots that hold their current value at every frame start: guess all of them,
		// drop those a frame does not reproduce, repeat.
		void solve()
		{
			for (unsigned slot = 0; slot < Slots::Count; ++slot)
				if (slots.info[slot].constant && slots.inRange(slot, request.state[slot]))
					assumed[slot] = request.state[slot];
			for (unsigned pass = 0;; ++pass)
			{
				build();
				bool changed = false;
				std::vector<unsigned> drop;
				for (unsigned slot = 0; slot < Slots::Count; ++slot)
					if (assumed[slot] && next(slot) != assumed[slot])
						drop.push_back(slot);
				for (unsigned slot : drop)
				{
					assumed[slot].reset();
					changed = true;
				}
				if (!changed)
					return;
				if (pass == 200)
				{
					assumed.fill({});
					build();
					return;
				}
			}
		}

		// Code. The values are emitted in order; a register is taken from the value used farthest ahead.

		using Gp = asmjit::x86::Gp;
		using Mem = asmjit::x86::Mem;
		static constexpr unsigned kRegisters = 11;
		struct Location
		{
			int reg = -1, stack = -1, home = -1;	// home: a slot that holds the value
			unsigned nextUse = 0;
		};
		struct Cold
		{
			asmjit::Label entry, back;
			Gp reg;
		};
		asmjit::x86::Assembler* a = nullptr;
		Gp file[kRegisters];
		int holder[kRegisters];
		unsigned locked = 0;
		std::vector<Location> location;
		std::vector<std::vector<int>> uses;
		std::vector<int> owner;	// per slot: the value whose home it is
		std::vector<int> freeStack;
		int stackSize = 0;
		int now = 0;
		std::vector<Cold> cold;
		const Gp scratch = asmjit::x86::rax, ring = asmjit::x86::r12, eram = asmjit::x86::r13, state = asmjit::x86::rbp;

		// Keeps what a store needs; returns the items to emit.
		std::vector<Item> prune()
		{
			std::vector<bool> needed(nodes.size());
			const auto need = [&](int v)
			{
				if (v >= 0)
					needed[v] = true;
			};
			std::vector<Item> kept;
			for (size_t i = items.size(); i-- > 0;)
			{
				const Item& item = items[i];
				if (item.dead)
					continue;
				if (item.what == Item::Value)
				{
					if (!needed[item.value])
						continue;
					const Node& n = nodes[item.value];
					need(n.a);
					need(n.b);
					if (n.kind == Kind::Const || n.kind == Kind::Slot)
						continue;
				}
				else
				{
					if (item.what == Item::Store)
					{
						const unsigned slot = unsigned(item.where);
						if (assumed[slot] && isConst(item.value) && valueOf(item.value) == *assumed[slot])
							continue;
						if (nodes[item.value].kind == Kind::Slot && nodes[item.value].imm == item.where)
							continue;
					}
					else
						need(item.where);
					need(item.value);
				}
				kept.push_back(item);
			}
			std::reverse(kept.begin(), kept.end());
			return kept;
		}

		bool usedLater(int v) const { return location[v].nextUse < uses[v].size(); }
		int nextUse(int v) const { return usedLater(v) ? uses[v][location[v].nextUse] : std::numeric_limits<int>::max(); }
		Mem slotMemory(unsigned slot) const
		{
			const auto& i = slots.info[slot];
			return asmjit::x86::ptr(Slots::isRing(slot) ? ring : state, int32_t(i.offset), i.size);
		}
		Mem stackMemory(int index) const { return asmjit::x86::dword_ptr(asmjit::x86::rsp, 16 + index * 4); }
		bool inMemory(int v) const
		{
			return location[v].stack >= 0 || (location[v].home >= 0 && slots.info[unsigned(location[v].home)].size == 4);
		}
		Mem memoryOf(int v) const { return location[v].home >= 0 ? slotMemory(unsigned(location[v].home)) : stackMemory(location[v].stack); }
		void release(int r)
		{
			location[holder[r]].reg = -1;
			holder[r] = -1;
		}
		int allocate()
		{
			int best = -1, distance = -1;
			for (unsigned r = 0; r < kRegisters; ++r)
			{
				if (holder[r] < 0)
				{
					if (!(locked & (1u << r)))
						return int(r);
					continue;
				}
				if (locked & (1u << r))
					continue;
				const int v = holder[r];
				int d = nextUse(v);
				// Dropping a value memory already holds costs a load at most.
				if (location[v].home < 0 && location[v].stack < 0 && d != std::numeric_limits<int>::max())
					d -= (d - now) / 4;
				if (d > distance)
				{
					distance = d;
					best = int(r);
				}
			}
			const int v = holder[best];
			if (usedLater(v) && location[v].home < 0 && location[v].stack < 0)
			{
				int s;
				if (freeStack.empty())
					s = stackSize++;
				else
				{
					s = freeStack.back();
					freeStack.pop_back();
				}
				location[v].stack = s;
				a->mov(stackMemory(s), file[best]);
			}
			release(best);
			return best;
		}
		void bind(int r, int v)
		{
			holder[r] = v;
			location[v].reg = r;
			locked |= 1u << r;
		}
		void loadInto(const Gp& d, int v)
		{
			if (isConst(v))
			{
				if (valueOf(v))
					a->mov(d, valueOf(v));
				else
					a->xor_(d, d);
			}
			else if (location[v].reg >= 0)
			{
				if (file[location[v].reg] != d)
					a->mov(d, file[location[v].reg]);
			}
			else if (location[v].home >= 0 && slots.info[unsigned(location[v].home)].size != 4)
				a->movzx(d, memoryOf(v));
			else
				a->mov(d, memoryOf(v));
		}
		Gp inRegister(int v)
		{
			if (location[v].reg < 0)
			{
				const int r = allocate();
				loadInto(file[r], v);
				bind(r, v);
			}
			locked |= 1u << location[v].reg;
			return file[location[v].reg];
		}
		void lock(int v)
		{
			if (v >= 0 && location[v].reg >= 0)
				locked |= 1u << location[v].reg;
		}
		// A value read here and again soon is worth a register.
		void prefer(int v)
		{
			if (v >= 0 && !isConst(v) && location[v].reg < 0 && (!inMemory(v) || nextUse(v) - now < 12))
				inRegister(v);
			lock(v);
		}
		// The register the result of an operation on v starts from: v's own when this was its last use.
		Gp startFrom(int v, int result)
		{
			if (!isConst(v) && location[v].reg >= 0 && !usedLater(v))
			{
				const int r = location[v].reg;
				release(r);
				bind(r, result);
				return file[r];
			}
			const int r = allocate();
			loadInto(file[r], v);
			bind(r, result);
			return file[r];
		}
		template <class F>
		void withOperand(int v, F&& f)
		{
			if (isConst(v))
				f(asmjit::Imm(valueOf(v)));
			else if (location[v].reg >= 0)
				f(file[location[v].reg]);
			else
				f(memoryOf(v));
		}
		bool dying(int v) const { return !isConst(v) && location[v].reg >= 0 && !usedLater(v); }

		void emitValue(int id)
		{
			const Node n = nodes[id];
			switch (n.kind)
			{
			case Kind::Add:
			case Kind::And:
			case Kind::Or:
			case Kind::Xor:
			{
				int l = n.a, r = n.b;
				prefer(l);
				prefer(r);
				if (!dying(l) && !isConst(r) && (dying(r) || (location[l].reg >= 0 && location[r].reg < 0)))
					std::swap(l, r);
				if (n.kind == Kind::Add && !dying(l) && location[l].reg >= 0 && (isConst(r) || location[r].reg >= 0))
				{
					const Gp x = file[location[l].reg].r64();
					const int d = allocate();
					if (isConst(r))
						a->lea(file[d], asmjit::x86::ptr(x, valueOf(r)));
					else
						a->lea(file[d], asmjit::x86::ptr(x, file[location[r].reg].r64()));
					bind(d, id);
					return;
				}
				const Gp d = startFrom(l, id);
				withOperand(r, [&](const auto& o) {
					switch (n.kind)
					{
					case Kind::Add: a->add(d, o); break;
					case Kind::And: a->and_(d, o); break;
					case Kind::Or: a->or_(d, o); break;
					default:
						if (isConst(r) && valueOf(r) == -1)
							a->not_(d);
						else
							a->xor_(d, o);
					}
				});
				return;
			}
			case Kind::Sub:
			{
				prefer(n.a);
				prefer(n.b);
				if (isConst(n.a))
				{
					const Gp d = startFrom(n.b, id);
					a->neg(d);
					if (valueOf(n.a))
						a->add(d, valueOf(n.a));
					return;
				}
				const Gp d = startFrom(n.a, id);
				withOperand(n.b, [&](const auto& o) { a->sub(d, o); });
				return;
			}
			case Kind::Mul:
			{
				if (isConst(n.b))
				{
					const int32_t c = valueOf(n.b);
					prefer(n.a);
					if (location[n.a].reg >= 0)
					{
						const Gp x = file[location[n.a].reg];
						const int d = dying(n.a) ? location[n.a].reg : allocate();
						if (c == 3 || c == 5 || c == 9)
							a->lea(file[d], asmjit::x86::ptr(x.r64(), x.r64(), c == 3 ? 1 : c == 5 ? 2 : 3));
						else
							a->imul(file[d], x, c);
						if (holder[d] >= 0)
							release(d);
						bind(d, id);
						return;
					}
					const int d = allocate();
					a->imul(file[d], memoryOf(n.a), c);
					bind(d, id);
					return;
				}
				int l = n.a, r = n.b;
				prefer(l);
				prefer(r);
				if (!dying(l) && dying(r))
					std::swap(l, r);
				const Gp d = startFrom(l, id);
				if (l == r)
					a->imul(d, d);
				else
					withRegOrMem(r, [&](const auto& o) { a->imul(d, o); });
				return;
			}
			case Kind::Shl:
			case Kind::Sar:
			case Kind::Shr:
			{
				prefer(n.a);
				const Gp d = startFrom(n.a, id);
				if (n.kind == Kind::Shl)
				{
					if (n.imm == 1)
						a->add(d, d);
					else
						a->shl(d, n.imm);
				}
				else if (n.kind == Kind::Sar)
					a->sar(d, n.imm);
				else
					a->shr(d, n.imm);
				return;
			}
			case Kind::Extend:
			{
				prefer(n.a);
				const Gp d = startFrom(n.a, id);
				if (n.imm == 8)
					a->movsx(d, d.r8());
				else if (n.imm == 16)
					a->movsx(d, d.r16());
				else
				{
					a->shl(d, 32 - n.imm);
					a->sar(d, 32 - n.imm);
				}
				return;
			}
			case Kind::Saturate:
			{
				prefer(n.a);
				const Gp d = startFrom(n.a, id);
				Cold c{a->newLabel(), a->newLabel(), d};
				// Times 256 overflows exactly when the value is not a 24-bit one.
				a->imul(scratch.r32(), d, 256);
				a->jo(c.entry);
				a->bind(c.back);
				cold.push_back(c);
				return;
			}
			case Kind::LoadEram:
			{
				const Mem from = eramMemory(n.a);
				if (dying(n.a))
				{
					const int r = location[n.a].reg;
					a->mov(file[r], from);
					release(r);
					bind(r, id);
					return;
				}
				const int d = allocate();
				a->mov(file[d], from);
				bind(d, id);
				return;
			}
			case Kind::LiveProduct:
			{
				prefer(n.a);
				const Gp d = startFrom(n.a, id);
				a->mov(scratch, asmjit::Imm(n.imm));
				a->movsx(scratch, asmjit::x86::word_ptr(scratch));
				a->movsxd(d.r64(), d);
				a->imul(d.r64(), scratch);
				a->sar(d.r64(), 7);
				a->mov(d, d);	// addresses use whole registers
				return;
			}
			case Kind::LiveWord:
			{
				const int d = allocate();
				a->mov(scratch, asmjit::Imm(n.imm));
				a->mov(file[d], asmjit::x86::dword_ptr(scratch));
				bind(d, id);
				return;
			}
			case Kind::TailProduct:
			{
				prefer(n.a);
				const Gp d = startFrom(n.a, id);
				a->mov(scratch, asmjit::x86::qword_ptr(asmjit::x86::rsp));
				a->movsxd(d.r64(), d);
				a->imul(d.r64(), asmjit::x86::qword_ptr(scratch, int32_t(offsetof(SpecFrame, tail) + size_t(n.imm) * 8)));
				a->sar(d.r64(), 7);
				a->mov(d, d);
				return;
			}
			case Kind::Const:
			case Kind::Slot: return;
			}
		}
		template <class F>
		void withRegOrMem(int v, F&& f)
		{
			if (location[v].reg >= 0)
				f(file[location[v].reg]);
			else
				f(memoryOf(v));
		}
		Mem eramMemory(int address)
		{
			if (isConst(address))
				return asmjit::x86::dword_ptr(eram, int32_t(uint32_t(valueOf(address)) * 4));
			return asmjit::x86::dword_ptr(eram, inRegister(address).r64(), 2);
		}
		void emitStoreSlot(unsigned slot, int v)
		{
			lock(v);
			const int displaced = owner[slot];
			if (displaced >= 0 && displaced != v)
			{
				if (usedLater(displaced))
					inRegister(displaced);
				location[displaced].home = -1;
				owner[slot] = -1;
			}
			const Mem to = slotMemory(slot);
			const unsigned size = slots.info[slot].size;
			if (isConst(v))
				a->mov(to, valueOf(v));
			else
			{
				const Gp r = inRegister(v);
				if (size == 1)
					a->mov(to, r.r8());
				else if (size == 2)
					a->mov(to, r.r16());
				else
					a->mov(to, r.r32());
				if (size == 4 && location[v].home < 0)
				{
					location[v].home = int(slot);
					owner[slot] = v;
				}
			}
		}
		void emitCycles()
		{
			using namespace asmjit::x86;
			const auto at = [&](size_t offset) { return qword_ptr(state, int32_t(offsetof(Runtime<N>, eram) + offset)); };
			a->mov(rax, at(offsetof(E, cycle)));
			const auto put = [&](const CycleValue& v, size_t offset)
			{
				if (!v.set)
					return;
				a->lea(rcx, ptr(rax, int32_t(v.offset)));
				a->mov(at(offset), rcx);
			};
			put(startNext, offsetof(E, cycleStartNext));
			put(startCurrent, offsetof(E, cycleStartCurrent));
			put(commitCycle, offsetof(E, cycleCommit));
			put(nextCommand, offsetof(E, nextCommandCycle));
			a->add(at(offsetof(E, cycle)), int32_t(cycle));
		}
		void emitBody(const std::vector<Item>& list)
		{
			location.assign(nodes.size(), {});
			uses.assign(nodes.size(), {});
			owner.assign(Slots::Count, -1);
			std::fill(std::begin(holder), std::end(holder), -1);
			const auto use = [&](int v, int i)
			{
				if (v >= 0 && !isConst(v) && (uses[v].empty() || uses[v].back() != i))
					uses[v].push_back(i);
			};
			const auto operands = [&](const Item& item) -> std::array<int, 2>
			{
				if (item.what == Item::Value)
					return {nodes[item.value].a, nodes[item.value].b};
				return {item.value, item.what == Item::StoreEram ? item.where : -1};
			};
			for (size_t i = 0; i < list.size(); ++i)
				for (int v : operands(list[i]))
					use(v, int(i));
			for (size_t v = 0; v < nodes.size(); ++v)
				if (nodes[v].kind == Kind::Slot && !uses[v].empty())
				{
					location[v].home = int(nodes[v].imm);
					owner[size_t(nodes[v].imm)] = int(v);
				}
			for (now = 0; now < int(list.size()); ++now)
			{
				const Item& item = list[size_t(now)];
				locked = 0;
				const auto ops = operands(item);
				for (int v : ops)
					if (v >= 0 && !isConst(v) && usedLater(v) && nextUse(v) == now)
						++location[v].nextUse;
				for (int v : ops)
					lock(v);
				if (item.what == Item::Value)
					emitValue(item.value);
				else if (item.what == Item::Store)
					emitStoreSlot(unsigned(item.where), item.value);
				else
				{
					const Mem to = eramMemory(item.where);
					if (isConst(item.value))
						a->mov(to, valueOf(item.value));
					else
						a->mov(to, inRegister(item.value));
				}
				for (int v : ops)
				{
					if (v < 0 || isConst(v) || usedLater(v))
						continue;
					if (location[v].reg >= 0)
						release(location[v].reg);
					if (location[v].stack >= 0)
					{
						freeStack.push_back(location[v].stack);
						location[v].stack = -1;
					}
				}
			}
			emitCycles();
		}

		// The stack frame's size is known after the body and patched into the prologue.
		static constexpr int kSaved = 8;
		void emitFunction(asmjit::CodeHolder& code)
		{
			using namespace asmjit::x86;
			const std::vector<Item> list = prune();
			const Gp pool[kRegisters] = {ecx, edx, ebx, esi, edi, r8d, r9d, r10d, r11d, r14d, r15d};
			std::copy(std::begin(pool), std::end(pool), std::begin(file));
			Assembler assembler(&code);
			a = &assembler;
			const Gp saved[kSaved] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
#ifdef _WIN32
			const Gp argument = rcx;
#else
			const Gp argument = rdi;
#endif
			for (const Gp& r : saved)
				a->push(r);
			const auto frameLabel = a->newLabel();
			a->bind(frameLabel);
			a->long_().sub(rsp, 0x7fffffff);
			const size_t subEnd = code.sectionById(0)->bufferSize();
			a->mov(qword_ptr(rsp), argument);
			a->mov(state, qword_ptr(argument, offsetof(SpecFrame, runtime)));
			a->mov(ring, qword_ptr(argument, offsetof(SpecFrame, ring)));
			a->mov(eram, qword_ptr(argument, offsetof(SpecFrame, eramMemory)));
			cold.clear();
			freeStack.clear();
			stackSize = 0;
			emitBody(list);
			const int frame = ((16 + stackSize * 4 + 15) & ~15) + 8;
			a->add(rsp, frame);
			for (int i = kSaved; i-- > 0;)
				a->pop(saved[i]);
			a->ret();
			for (const Cold& c : cold)
			{
				a->bind(c.entry);
				a->sar(c.reg, 31);
				a->xor_(c.reg, 0x7fffff);
				a->jmp(c.back);
			}
			const int32_t size = frame;
			if (size > 4000)
				throw Unsupported();	// a larger frame would have to probe the stack
			std::memcpy(code.sectionById(0)->buffer().data() + subEnd - 4, &size, 4);
		}

		Specializer(const SpecRequest<N>& r, const CoreProgram (&g)[2]) : request(r), program(r.program), graphs(g) {}

	public:
		struct Result
		{
			SpecFn kernel = nullptr;
			size_t codeSize = 0, values = 0;
			std::vector<SpecAssumption> assumptions;
			bool transfers = false;
		};

		// Whether a runtime image between frames is one the kernel was compiled for.
		static bool accepts(const Runtime<N>& rt, const std::vector<SpecAssumption>& assumptions)
		{
			const auto& slots = Slots::get();
			for (unsigned slot = 0; slot < Slots::Count; ++slot)
				if (!slots.inRange(slot, slots.read(rt, slot)))
					return false;
			for (const auto& s : assumptions)
				if (slots.read(rt, s.slot) != s.value)
					return false;
			return true;
		}

		static Result compile(asmjit::JitRuntime& runtime, const SpecRequest<N>& request)
		{
			Result result;
			const auto& p = request.program;
			if (N == 0 || request.clocks != FRAME_CLOCKS || !p.rawSplit() || p.extended())
				return result;
			ProgramSnapshot& decoded = const_cast<ProgramSnapshot&>(p);
			decoded.decode();
			CoreProgram graphs[2];
			graphs[1] = CoreProgram::build(p, 1, request.clocks);
			graphs[0] = CoreProgram::build(p, 0, request.clocks, graphs[1].gramCycles);
			Specializer s(request, graphs);
			asmjit::CodeHolder code;
			code.init(runtime.environment());
			struct Errors final : asmjit::ErrorHandler
			{
				bool failed = false;
				void handleError(asmjit::Error, const char*, asmjit::BaseEmitter*) override { failed = true; }
			} errors;
			code.setErrorHandler(&errors);
			try
			{
				s.solve();
				s.emitFunction(code);
			}
			catch (const Unsupported&)
			{
				return result;
			}
			if (errors.failed || runtime.add(&result.kernel, &code) != asmjit::kErrorOk)
			{
				result.kernel = nullptr;
				return result;
			}
			result.codeSize = code.codeSize();
			result.values = s.nodes.size();
			result.transfers = s.startCurrent.set;
			for (unsigned slot = 0; slot < Slots::Count; ++slot)
				if (s.assumed[slot])
					result.assumptions.push_back({uint16_t(slot), *s.assumed[slot]});
			return result;
		}
	};

	// One code allocator for every ESP; asmjit's JitAllocator is thread safe.
	inline asmjit::JitRuntime& jitRuntime()
	{
		static asmjit::JitRuntime runtime;
		return runtime;
	}

	// When the second tier compiles and when its kernel may run. The first tier runs every other frame,
	// with the same result, so nothing here is audible.
	template <int N>
	class SecondTier
	{
		using Ip = Interpreter<N>;
		static constexpr uint64_t kSettleFrames = 1024;		// without a write to a constant word
		static constexpr uint64_t kCoolFrames = 44100;		// a live word unwritten this long is constant again
		static constexpr uint64_t kRetryFrames = 88200, kLongestRetry = kRetryFrames << 6;

		struct Kernel
		{
			SpecFn kernel = nullptr;
			std::vector<SpecAssumption> assumptions;
			size_t codeSize = 0;
			bool transfers = false;	// the program starts delay memory transfers
			~Kernel()
			{
				if (kernel)
					jitRuntime().release(kernel);
			}
		};
		using KernelPtr = std::unique_ptr<Kernel>;
		struct Key
		{
			uint64_t structure = 0, words = 0;
			uint32_t configuration = 0;
			bool operator==(const Key& o) const { return structure == o.structure && words == o.words && configuration == o.configuration; }
		};

	public:
		struct Statistics
		{
			uint64_t frames = 0, compiles = 0, codeSize = 0, assumptions = 0;
		};

		SecondTier()
			: m_compiler([](const SpecRequest<N>& request) {
				const auto r = Specializer<N>::compile(jitRuntime(), request);
				auto k = std::make_unique<Kernel>();
				k->kernel = r.kernel;
				k->codeSize = r.codeSize;
				k->transfers = r.transfers;
				k->assumptions = r.assumptions;
				return k;
			})
		{
		}
		void setSynchronous(bool synchronous) { m_compiler.setSynchronous(synchronous); }
		const Statistics& statistics() const { return m_stats; }

		// The state changed other than by running a frame.
		void stateChanged() { m_entered = false; }
		// A host write to GRAM, whose operand in the next frame is `slot`.
		void input(uint8_t slot, int32_t value)
		{
			if (m_inputs.value[slot] != value)
			{
				if (m_seen[slot])
					m_inputs.varies.set(slot);
				m_inputs.value[slot] = value;
				m_entered = false;
			}
			else if (!m_assumedInputs[slot])
				m_entered = m_entered && value >= -0x800000 && value <= 0x7fffff;
			m_seen.set(slot);
			m_writing.set(slot);
		}
		// An input that varies does not disturb a kernel that reads it, so the check above only has to
		// be repeated when it could fail.
		void variableInput(uint8_t slot, int32_t value)
		{
			m_inputs.value[slot] = value;
			m_writing.set(slot);
			if (value < -0x800000 || value > 0x7fffff)
				m_entered = false;
		}
		bool varies(uint8_t slot) const { return m_inputs.varies[slot]; }

		// Runs the frame if there is a kernel for exactly this program and state.
		bool run(Ip& ip, uint32_t clocks, uint32_t configuration)
		{
			m_inputs.written = m_writing;
			m_writing.reset();
			++m_frame;
			ip.setWordClock(m_frame);
			if (clocks != FRAME_CLOCKS || (ip.config(1) & 0x40))
				return false;
			const Key key{ip.structureGeneration(), ip.constantWordGeneration(), configuration};
			adopt(ip, key);
			if (m_kernel && !(m_kernelKey == key))
				drop();
			if (!m_kernel)
			{
				if (!m_compiler.inFlight() && m_frame >= m_retry && m_frame - ip.lastConstantWordWrite() >= kSettleFrames)
				{
					ip.coolWords(m_frame, kCoolFrames / 4);
					request(ip, clocks, key);
				}
				if (!m_kernel)
					return false;
			}
			else if (m_frame >= m_refresh && !m_compiler.inFlight())
			{
				m_refresh = m_frame + kCoolFrames;
				if (ip.coolWords(m_frame, kCoolFrames))
					return request(ip, clocks, {key.structure, ip.constantWordGeneration(), key.configuration}), false;
			}
			auto& rt = ip.runtime();
			if (!m_entered || (m_assumedInputs & ~m_inputs.written).any())
			{
				if ((m_assumedInputs & ~m_inputs.written).any() || !Specializer<N>::accepts(rt, m_kernel->assumptions))
				{
					// Not the state it was compiled for; it may come back soon (an input that went on).
					if (++m_refused >= kSettleFrames)
					{
						drop();
						m_refused = 0;
					}
					return false;
				}
				m_entered = true;
			}
			m_refused = 0;
			SpecFrame& f = m_call;
			f.runtime = &rt;
			f.ring = rt.core[0].iram + rt.core[0].iramPos;
			f.eramMemory = rt.eram.memory.get();
			if (m_tailGeneration != ip.tailGeneration())
			{
				m_tailGeneration = ip.tailGeneration();
				for (unsigned c = 0; c < 2; ++c)
					for (unsigned k = 0; k < 5; ++k)
						f.tail[c][k] = ip.tailCoefficient(c, k);
			}
			m_kernel->kernel(&f);
			// Every transfer captures the write latch's packed code too, which only the compressed format reads.
			if (m_kernel->transfers)
				rt.eram.writePackedNext = packEram(rt.eram.writeLatchNext);
			++m_stats.frames;
			return true;
		}

		// Up to `frames` more frames after one that run() ran, with nothing but the board's audio in
		// between: what run() and its callers check holds from frame to frame, except for what is
		// checked here. Per frame the outputs are read, `inputs` written and the frame boundary done, as
		// the board does it. Stops early after a frame that leaves something to do (an interrupt edge, an
		// input that changed for the first time). Returns the frames run.
		uint32_t runSteady(Ip& ip, uint32_t frames, const AudioFrames& io)
		{
			std::bitset<IRAM_SIZE> writing;
			uint8_t slots[AudioFrames::kInputs + AudioFrames::kExternal];
			unsigned count = 0;
			// The frame ran, the rings have yet to turn: the slot an operand names in the next frame.
			for (unsigned i = 0; i < AudioFrames::kInputs; ++i)
				slots[count++] = uint8_t(AudioFrames::input(i) + 1);
			if (io.external)
				for (unsigned i = 0; i < AudioFrames::kExternal; ++i)
					slots[count++] = uint8_t(AudioFrames::externalInput(i) + 1);
			for (unsigned i = 0; i < count; ++i)
				writing.set(slots[i]);
			if (!m_kernel || !m_entered || m_compiler.inFlight() || m_frame + frames >= m_refresh || m_writing != writing ||
				(m_assumedInputs & ~writing).any())
				return 0;
			bool variable[AudioFrames::kInputs + AudioFrames::kExternal];
			for (unsigned i = 0; i < count; ++i)
				variable[i] = m_inputs.varies[slots[i]];
			auto& rt = ip.runtime();
			const auto& eram = rt.eram;
			const SpecFn kernel = m_kernel->kernel;
			const bool transfers = m_kernel->transfers;
			uint32_t f = 0;
			while (f < frames && m_entered && !ip.dintEdgeCount() && !eram.active() && !eram.deferredCommand &&
				eram.nextCommandCycle <= eram.cycle && ip.batchedFrameReady())
			{
				m_call.ring = rt.core[0].iram + rt.core[0].iramPos;
				kernel(&m_call);
				if (transfers)
					rt.eram.writePackedNext = packEram(rt.eram.writeLatchNext);
				ip.finishBatchedFrame(FRAME_CLOCKS);
				int32_t* const gram = rt.gram + rt.core[0].iramPos;
				io.readOutputs(gram, f);
				for (unsigned i = 0; i < count; ++i)
				{
					// In range: a 32-bit word without its low 8 bits.
					const int32_t value = i < AudioFrames::kInputs ? io.in[AudioFrames::kInputs * f + i] >> 8
						: io.external[AudioFrames::kExternal * f + i - AudioFrames::kInputs] >> 8;
					gram[slots[i] - 1] = value;
					if (variable[i])
						m_inputs.value[slots[i]] = value;
					else
						input(slots[i], value);
				}
				ip.sync();
				++f;
			}
			m_inputs.written = m_writing = writing;
			m_frame += f;
			ip.setWordClock(m_frame);
			m_stats.frames += f;
			return f;
		}

	private:
		void drop()
		{
			m_compiler.retire(std::move(m_kernel));
			m_kernel = nullptr;
			m_entered = false;
		}
		void request(Ip& ip, uint32_t clocks, const Key& key)
		{
			m_requestKey = key;
			++m_stats.compiles;
			m_compiler.kick([&](SpecRequest<N>& r) { fill(r, ip, clocks); });
			if (m_compiler.synchronous())
				adopt(ip, key);
		}
		void fill(SpecRequest<N>& r, const Ip& ip, uint32_t clocks)
		{
			r.program.capture(ip);
			for (unsigned c = 0; c < 2; ++c)
			{
				r.live[c] = ip.liveWords(c);
				r.coef16[c] = ip.coefficientTable(c);
			}
			r.eramImm = ip.eramImmediateTable();
			r.inputs = m_inputs;
			r.clocks = clocks;
			const auto& slots = SpecSlots<N>::get();
			for (unsigned slot = 0; slot < r.state.size(); ++slot)
				r.state[slot] = slots.read(ip.runtime(), slot);
			m_requestInputs = m_inputs.written;
		}
		void adopt(Ip& ip, const Key& key)
		{
			if (!m_compiler.inFlight())
				return;
			KernelPtr result;
			if (!m_compiler.poll([&](SpecRequest<N>& r) { fill(r, ip, FRAME_CLOCKS); }, result))
				return;
			if (!(m_requestKey == key))
			{
				if (result)
					m_compiler.retire(std::move(result));
				return;
			}
			if (!result || !result->kernel)
			{
				// Not a program for this tier, or not with these live words.
				m_retryDelay = m_failedStructure == key.structure ? std::min(m_retryDelay * 2, kLongestRetry) : kRetryFrames;
				m_failedStructure = key.structure;
				m_retry = m_frame + m_retryDelay;
				return;
			}
			if (m_kernel)
				drop();
			m_kernel = std::move(result);
			m_kernelKey = m_requestKey;
			m_entered = false;
			m_refused = 0;
			m_refresh = m_frame + kCoolFrames;
			m_assumedInputs.reset();
			for (const auto& s : m_kernel->assumptions)
				if (s.slot >= SpecSlots<N>::Gram && s.slot < SpecSlots<N>::Rings && m_requestInputs[s.slot - SpecSlots<N>::Gram])
					m_assumedInputs.set(s.slot - SpecSlots<N>::Gram);
			m_stats.codeSize = m_kernel->codeSize;
			m_stats.assumptions = m_kernel->assumptions.size();
		}

		Statistics m_stats;
		SpecFrame m_call{};
		KernelPtr m_kernel;
		Key m_kernelKey, m_requestKey;
		SpecInputs m_inputs;
		std::bitset<IRAM_SIZE> m_seen, m_writing, m_requestInputs;
		std::bitset<IRAM_SIZE> m_assumedInputs;	// inputs the kernel takes as constants
		bool m_entered = false;		// the state is one the kernel left, or was checked
		uint64_t m_frame = 0, m_refresh = 0, m_retry = 0, m_retryDelay = kRetryFrames, m_refused = 0;
		uint64_t m_failedStructure = ~0ull, m_tailGeneration = ~0ull;
		// Last, so its thread is joined before anything a compile touches goes away.
		chips::JitCompileWorker<chips::JitCompile::Worker, SpecRequest<N>, KernelPtr> m_compiler;
	};
}
#endif
