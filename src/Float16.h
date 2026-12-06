#pragma once

#include <bit>
#include <cstdint>

namespace muyo_llm
{
/// IEEE 754 binary16 conversion, bit-exact and independent of a maths library.
///
/// The model tests need to turn an F16 weight into the F32 value a CPU reference multiplies, and
/// MatVec needs the reverse to build an F16 input. GLM used to provide that, but GLM was part of
/// Muyo's engine target and left with it (#318); a header of bit operations is smaller than carrying
/// a second copy of that dependency and has no build-system cost.
///
/// Rounding is to nearest, ties to even, matching IEEE binary16 and the shader's F16 storage. It is
/// deliberately not the old `glm::packHalf2x16` behaviour: the GLM the removed engine target carried
/// rounded ties away from zero (measured: 6314 differences in 20M inputs, e.g. 0.00107049942 becomes
/// 0x1462 here and 0x1463 in GLM). The exact comparison against `_Float16` is the acceptance.
///
/// @param value Finite, infinite or NaN F32 value.
/// @return Its binary16 encoding, including infinity and NaN.
inline uint16_t FloatToHalf(float value)
{
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    const uint32_t mantissa = bits & 0x007FFFFFU;
    const int32_t rawExponent = static_cast<int32_t>((bits >> 23) & 0xFFU);

    if (rawExponent == 0xFF)
    {
        // Infinity keeps its mantissa at zero; a NaN keeps a non-zero one so it stays a NaN.
        return static_cast<uint16_t>(sign | 0x7C00U | (mantissa != 0 ? 0x0200U | (mantissa >> 13) : 0U));
    }

    // Re-bias the exponent: F32 has a bias of 127, binary16 one of 15.
    const int32_t exponent = rawExponent - 127 + 15;
    if (exponent >= 0x1F)
    {
        return static_cast<uint16_t>(sign | 0x7C00U);  // Overflow to infinity.
    }
    if (exponent <= 0)
    {
        if (exponent < -10)
        {
            return sign;  // Below half the smallest subnormal: rounds to zero.
        }
        // Subnormal: the implicit leading one moves into the mantissa, then shift it into place. The
        // rounding test uses the significand *with* that one, because at the smallest exponents the
        // round bit is the implicit bit itself.
        const uint32_t significand = mantissa | 0x00800000U;
        const uint32_t shift = static_cast<uint32_t>(14 - exponent);
        uint32_t half = significand >> shift;
        const uint32_t roundBit = 1U << (shift - 1);
        if ((significand & roundBit) != 0 && ((significand & (roundBit - 1)) != 0 || (half & 1U) != 0))
        {
            ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }

    uint16_t half = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13));
    const uint32_t remainder = mantissa & 0x1FFFU;
    if (remainder > 0x1000U || (remainder == 0x1000U && (half & 1U) != 0))
    {
        ++half;  // The carry may overflow into the exponent, which is the correct rounding.
    }
    return half;
}

/// @param value Binary16 encoding.
/// @return The F32 value it represents, including infinity, NaN and subnormals.
inline float HalfToFloat(uint16_t value)
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000U) << 16;
    const uint32_t exponent = (value >> 10) & 0x1FU;
    uint32_t mantissa = value & 0x3FFU;

    if (exponent == 0)
    {
        if (mantissa == 0)
        {
            return std::bit_cast<float>(sign);  // Signed zero.
        }
        // Subnormal: normalise the mantissa and re-bias its exponent.
        int32_t normalExponent = 127 - 15 + 1;
        while ((mantissa & 0x400U) == 0)
        {
            mantissa <<= 1;
            --normalExponent;
        }
        mantissa &= 0x3FFU;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(normalExponent) << 23) | (mantissa << 13));
    }
    if (exponent == 0x1F)
    {
        return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13));
    }
    return std::bit_cast<float>(sign | ((exponent - 15 + 127) << 23) | (mantissa << 13));
}
}  // namespace muyo_llm
