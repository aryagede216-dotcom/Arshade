#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// Kontrol SSAO_Mod (PC MXAO + Character Outline)
static bool  g_shaderEnabled      = false;
static float g_mxaoIntensity      = 1.25f;
static float g_mxaoRadius         = 1.10f;
static float g_bloomIntensity     = 0.35f;
static float g_sharpen            = 0.25f;
static float g_contrast           = 1.04f;
static float g_saturation         = 1.05f;
static float g_technicolor        = 0.30f;

static bool  g_outlineEnabled     = true;
static float g_outlineIntensity   = 0.75f;
static float g_outlineThickness   = 1.10f;

// Kontrol AML Graphics & Color Preset
static bool  g_amlEnabled         = false;
static float g_amlVibrance        = 0.45f;
static float g_amlBloom           = 0.30f;
static float g_amlContrast        = 1.06f;
static float g_amlSharpen         = 0.22f;
static float g_amlWarmth          = 0.25f;
static int   g_presetMode         = 0; // 0: ARShade HD, 1: SkyGfx PS2, 2: SA_DirectX

// Kontrol Converted Headlight Mod (net.deprau.headlight -> iOS Metal)
static bool  g_headlightEnabled   = false;
static float g_headlightBeam      = 0.85f;
static float g_headlightSpread    = 0.75f;
static float g_headlightSpecular  = 0.65f;
static float g_headlightCorona    = 0.70f;
static int   g_headlightColorMode = 0; // 0: Xenon HID (6000K), 1: Halogen (3500K), 2: Golden (2800K)

// Area pengecualian jendela menu ImGui
static bool  g_ovActive           = false;
static float g_ovX                = 0.0f;
static float g_ovY                = 0.0f;
static float g_ovW                = 0.0f;
static float g_ovH                = 0.0f;

static char  g_amlDebugBuf[128]   = "Metal Shaders + Headlight: SIAP";

// 32 float = 128 byte (aligned 16-byte untuk Metal buffer)
struct ShaderUniforms {
    float ssaoEnabled;
    float mxaoIntensity;
    float mxaoRadius;
    float bloomIntensity;

    float sharpen;
    float contrast;
    float saturation;
    float technicolor;

    float amlEnabled;
    float amlVibrance;
    float amlBloom;
    float amlContrast;

    float amlSharpen;
    float amlWarmth;
    float presetMode;
    float outlineEnabled;

    float outlineIntensity;
    float outlineThickness;
    float headlightEnabled;
    float headlightBeam;

    float headlightSpread;
    float headlightSpecular;
    float headlightCorona;
    float headlightColorMode;

    float resX;
    float resY;
    float ovActive;
    float ovX;

    float ovY;
    float ovW;
    float ovH;
    float _pad0;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;
static Class                      g_rpdCls       = Nil;

static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float ssaoEnabled;
    float mxaoIntensity;
    float mxaoRadius;
    float bloomIntensity;

    float sharpen;
    float contrast;
    float saturation;
    float technicolor;

    float amlEnabled;
    float amlVibrance;
    float amlBloom;
    float amlContrast;

    float amlSharpen;
    float amlWarmth;
    float presetMode;
    float outlineEnabled;

    float outlineIntensity;
    float outlineThickness;
    float headlightEnabled;
    float headlightBeam;

    float headlightSpread;
    float headlightSpecular;
    float headlightCorona;
    float headlightColorMode;

    float resX;
    float resY;
    float ovActive;
    float ovX;

    float ovY;
    float ovW;
    float ovH;
    float _pad0;
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut vs_main(uint vid [[vertex_id]]) {
    constexpr float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    constexpr float2 uv[3]  = { float2(0.0, 1.0),  float2(2.0, 1.0),  float2(0.0, -1.0) };
    VertexOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

inline half getLuma(half3 c) {
    return dot(c, half3(0.2126h, 0.7152h, 0.0722h));
}

inline half getDepthProxy(half3 c) {
    half l = getLuma(c);
    half skyBias = max(0.0h, c.b - c.r) * 0.12h;
    return l + skyBias;
}

inline float ign(float2 p) {
    return fract(52.9829189f * fract(dot(p, float2(0.06711056f, 0.00583715f))));
}

inline bool isInImGuiRect(float2 uv, constant Uniforms& u) {
    if (u.ovActive < 0.5f || u.ovW <= 0.005f || u.ovH <= 0.005f) return false;
    return (uv.x >= u.ovX && uv.x <= (u.ovX + u.ovW) &&
            uv.y >= u.ovY && uv.y <= (u.ovY + u.ovH));
}

inline half3 getHeadlightTint(int hlMode) {
    if (hlMode == 1) {
        // Halogen Klasik (3500K Putih Hangat)
        return half3(1.08h, 1.00h, 0.86h);
    } else if (hlMode == 2) {
        // Golden Foglight (2800K Kuning Emas)
        return half3(1.16h, 1.02h, 0.70h);
    }
    // Xenon HID (6000K Putih-Biru Tajam)
    return half3(0.94h, 1.00h, 1.14h);
}

constant float2 kPairDirs[6] = {
    float2( 1.000,  0.000),
    float2( 0.500,  0.866),
    float2(-0.500,  0.866),
    float2( 0.866,  0.500),
    float2( 0.000,  1.000),
    float2(-0.866,  0.500)
};

constant float kPairRings[6] = {
    0.32, 0.45, 0.60, 0.75, 0.90, 1.05
};

// Half-Resolution Pass:
// R = PC-Style Pairwise Contact MXAO
// GBA = HDR Soft Bloom + Headlight Ground Beam & Corona Scatter
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;

    if (isInImGuiRect(uv, u)) {
        return half4(1.0h, 0.0h, 0.0h, 0.0h);
    }

    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half3 c0 = colorTex.sample(s, uv).rgb;
    half3 cL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
    half3 cR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
    half3 cD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
    half3 cU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
    half3 smoothCenter = (c0 * 2.0h + cL + cR + cD + cU) * (1.0h / 6.0h);
    half z0 = getDepthProxy(smoothCenter);

    float angle = ign(in.position.xy) * 6.2831853f;
    float sA = sin(angle);
    float cA = cos(angle);

    // --- 1. PC-Style Pairwise Horizon Contact MXAO ---
    half ao = 1.0h;
    if (u.ssaoEnabled > 0.5f && u.mxaoIntensity > 0.01f && uv.y > 0.04) {
        float baseRad = max(2.0, u.mxaoRadius * 11.5 * (u.resY / 1080.0));
        half occSum = 0.0h;
        half weightSum = 0.0h;

        for (int i = 0; i < 6; i++) {
            float2 dir = kPairDirs[i];
            float2 rotDir = float2(dir.x * cA - dir.y * sA, dir.x * sA + dir.y * cA);
            float dist = baseRad * kPairRings[i];
            float2 offset = rotDir * texel * dist;

            float2 uv1 = clamp(uv + offset, float2(0.002), float2(0.998));
            float2 uv2 = clamp(uv - offset, float2(0.002), float2(0.998));

            half z1 = getDepthProxy(colorTex.sample(s, uv1).rgb);
            half z2 = getDepthProxy(colorTex.sample(s, uv2).rgb);

            half dz1 = z1 - z0;
            half dz2 = z2 - z0;

            half valid1 = 1.0h - smoothstep(0.18h, 0.34h, abs(dz1));
            half valid2 = 1.0h - smoothstep(0.18h, 0.34h, abs(dz2));

            half netRise = max(0.0h, (dz1 * valid1) + (dz2 * valid2));
            half cavityBoost = max(0.0h, min(dz1 * valid1, dz2 * valid2)) * 1.45h;
            half horizonOcc = smoothstep(0.025h, 0.24h, netRise + cavityBoost);

            half falloff = half(1.15f - kPairRings[i] * 0.55f);
            occSum += horizonOcc * falloff;
            weightSum += falloff;
        }

        half rawAO = occSum / max(weightSum, 0.001h);
        rawAO = pow(saturate(rawAO * 1.35h), 1.35h);
        ao = 1.0h - saturate(rawAO * half(u.mxaoIntensity * 0.95f));
    }

    // --- 2. HDR Bloom + Headlight Volumetric Beam & Corona Scatter ---
    half3 lightScatter = half3(0.0h);
    bool doSSAO = (u.ssaoEnabled > 0.5f && u.bloomIntensity > 0.01f);
    bool doAML  = (u.amlEnabled > 0.5f && u.amlBloom > 0.01f);
    bool doHL   = (u.headlightEnabled > 0.5f);

    if (doSSAO || doAML || doHL) {
        int mode = int(u.presetMode + 0.5f);
        float radiusMult = (mode == 1) ? 7.5 : 6.2;
        if (doHL) {
            radiusMult = max(radiusMult, 7.0 + u.headlightSpread * 5.5);
        }
        float bloomRad = radiusMult * (u.resY / 1080.0);
        half kneeStart = doHL ? 0.64h : ((mode == 1) ? 0.70h : 0.76h);

        // Bias vertikal untuk memproyeksikan cahaya lampu ke permukaan jalan di bawahnya
        float roadMask = smoothstep(0.38, 0.78, uv.y);
        float beamDrop = doHL ? (u.headlightSpread * 16.0 * (u.resY / 1080.0) * roadMask) : 0.0;

        int hlMode = int(u.headlightColorMode + 0.5f);
        half3 hlTint = getHeadlightTint(hlMode);

        for (int i = 0; i < 6; i++) {
            float2 dir = kPairDirs[i];
            float2 rotDir = float2(dir.x * cA - dir.y * sA, dir.x * sA + dir.y * cA);
            float2 stepOff = rotDir * texel * bloomRad * (0.45 + 0.55 * kPairRings[i]);
            float2 projShift = float2(0.0, -texel.y * beamDrop * kPairRings[i]);

            half3 b1 = colorTex.sample(s, clamp(uv + stepOff + projShift, float2(0.002), float2(0.998))).rgb;
            half3 b2 = colorTex.sample(s, clamp(uv - stepOff + projShift, float2(0.002), float2(0.998))).rgb;

            half l1 = getLuma(b1);
            half l2 = getLuma(b2);

            half k1 = smoothstep(kneeStart, 0.98h, l1);
            half k2 = smoothstep(kneeStart, 0.98h, l2);

            half3 s1 = b1 * (k1 * k1);
            half3 s2 = b2 * (k2 * k2);

            if (doHL) {
                // Terapkan temperatur warna Xenon/Halogen/Golden pada lampu putih (bukan lampu rem merah)
                half isRed1 = smoothstep(0.12h, 0.35h, b1.r - max(b1.g, b1.b));
                half isRed2 = smoothstep(0.12h, 0.35h, b2.r - max(b2.g, b2.b));
                s1 *= mix(hlTint, half3(1.12h, 0.88h, 0.85h), isRed1);
                s2 *= mix(hlTint, half3(1.12h, 0.88h, 0.85h), isRed2);
            }

            lightScatter += (s1 + s2);
        }
        lightScatter *= (1.0h / 12.0h);
    }

    return half4(ao, lightScatter.r, lightScatter.g, lightScatter.b);
}

// Full-Resolution Composite Pass:
// AA + RCAS + Bilateral MXAO + Headlight Beam/Specular/Corona + Outline + Color Grading
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = in.uv;
    half4 base = colorTex.sample(s, uv);
    if (isInImGuiRect(uv, u)) return base;

    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    half3 col = base.rgb;

    half3 nL  = colorTex.sample(s, uv + float2(-texel.x,  0.0)).rgb;
    half3 nR  = colorTex.sample(s, uv + float2( texel.x,  0.0)).rgb;
    half3 nD  = colorTex.sample(s, uv + float2( 0.0, -texel.y)).rgb;
    half3 nU  = colorTex.sample(s, uv + float2( 0.0,  texel.y)).rgb;
    half3 nNW = colorTex.sample(s, uv + float2(-texel.x, -texel.y)).rgb;
    half3 nNE = colorTex.sample(s, uv + float2( texel.x, -texel.y)).rgb;
    half3 nSW = colorTex.sample(s, uv + float2(-texel.x,  texel.y)).rgb;
    half3 nSE = colorTex.sample(s, uv + float2( texel.x,  texel.y)).rgb;

    half lC  = getLuma(col);
    half lL  = getLuma(nL);
    half lR  = getLuma(nR);
    half lD  = getLuma(nD);
    half lU  = getLuma(nU);
    half lNW = getLuma(nNW);
    half lNE = getLuma(nNE);
    half lSW = getLuma(nSW);
    half lSE = getLuma(nSE);

    half lMin = min(lC, min(min(min(lL, lR), min(lD, lU)), min(min(lNW, lNE), min(lSW, lSE))));
    half lMax = max(lC, max(max(max(lL, lR), max(lD, lU)), max(max(lNW, lNE), max(lSW, lSE))));
    half edgeContrast = lMax - lMin;

    // 1. Directional Subpixel Anti-Aliasing
    if (edgeContrast > 0.12h) {
        half edgeH = abs((lNW + lNE) - (lSW + lSE)) + 2.0h * abs(lU - lD);
        half edgeV = abs((lNW + lSW) - (lNE + lSE)) + 2.0h * abs(lL - lR);
        bool isHoriz = (edgeH >= edgeV);

        float2 subOffset = isHoriz ? float2(0.0, texel.y * 0.45) : float2(texel.x * 0.45, 0.0);
        half3 subA = colorTex.sample(s, uv + subOffset).rgb;
        half3 subB = colorTex.sample(s, uv - subOffset).rgb;
        half3 tent = (2.0h * (nL + nR + nD + nU) + (nNW + nNE + nSW + nSE)) * (1.0h / 12.0h);
        half3 aaTarget = mix(0.5h * (subA + subB), tent, 0.35h);

        half aaStrength = smoothstep(0.12h, 0.48h, edgeContrast) * 0.45h;
        col = mix(col, aaTarget, aaStrength);
    }

    // 2. Balanced RCAS Sharpening
    float sharpSSAO = (u.ssaoEnabled > 0.5f) ? u.sharpen : 0.0f;
    float sharpAML  = (u.amlEnabled > 0.5f)  ? u.amlSharpen : 0.0f;
    float activeSharpen = max(sharpSSAO, sharpAML);

    if (activeSharpen > 0.01f) {
        half rcasMin = min(lC, min(min(lL, lR), min(lD, lU)));
        half rcasMax = max(lC, max(max(lL, lR), max(lD, lU)));
        half peak = max(0.001h, rcasMax);
        half amp = saturate(min(rcasMin, 1.0h - rcasMax) / peak);
        amp = sqrt(amp);

        half brightDamp = 1.0h - smoothstep(0.65h, 0.95h, lC);
        half weight = -amp * clamp(half(activeSharpen) * 0.16h * brightDamp, 0.0h, 0.24h);
        half3 rcasSum = nL + nR + nD + nU;
        col = saturate((col + rcasSum * weight) / (1.0h + 4.0h * weight));
    }

    // 3. Bilateral Edge-Preserving MXAO, Bloom, & Headlight Projection
    bool hasAO = (u.ssaoEnabled > 0.5f && u.mxaoIntensity > 0.01f);
    float bloomSSAO = (u.ssaoEnabled > 0.5f) ? u.bloomIntensity : 0.0f;
    float bloomAML  = (u.amlEnabled > 0.5f)  ? u.amlBloom : 0.0f;
    float activeBloom = max(bloomSSAO, bloomAML);
    bool hasHL = (u.headlightEnabled > 0.5f);

    if (hasAO || activeBloom > 0.01f || hasHL) {
        float2 halfTexel = texel * 1.5;
        float2 uv0 = uv + float2(-halfTexel.x, -halfTexel.y);
        float2 uv1 = uv + float2( halfTexel.x, -halfTexel.y);
        float2 uv2 = uv + float2(-halfTexel.x,  halfTexel.y);
        float2 uv3 = uv + float2( halfTexel.x,  halfTexel.y);

        half4 aux0 = aoTex.sample(s, uv0);
        half4 aux1 = aoTex.sample(s, uv1);
        half4 aux2 = aoTex.sample(s, uv2);
        half4 aux3 = aoTex.sample(s, uv3);

        if (hasAO) {
            half dL0 = abs(getLuma(colorTex.sample(s, uv0).rgb) - lC);
            half dL1 = abs(getLuma(colorTex.sample(s, uv1).rgb) - lC);
            half dL2 = abs(getLuma(colorTex.sample(s, uv2).rgb) - lC);
            half dL3 = abs(getLuma(colorTex.sample(s, uv3).rgb) - lC);

            half w0 = exp(-dL0 * dL0 * 55.0h);
            half w1 = exp(-dL1 * dL1 * 55.0h);
            half w2 = exp(-dL2 * dL2 * 55.0h);
            half w3 = exp(-dL3 * dL3 * 55.0h);
            half wTot = max(w0 + w1 + w2 + w3, 0.001h);

            half bilateralAO = (aux0.r * w0 + aux1.r * w1 + aux2.r * w2 + aux3.r * w3) / wTot;
            half skyProtect = 1.0h - smoothstep(0.75h, 0.94h, lC);
            half finalAO = mix(1.0h, bilateralAO, 0.92h * skyProtect);
            col *= finalAO;
        }

        half3 scatter = 0.25h * (aux0.gba + aux1.gba + aux2.gba + aux3.gba);

        if (activeBloom > 0.01f) {
            half3 glow = scatter;
            int mode = int(u.presetMode + 0.5f);
            if (mode == 1) {
                glow *= half3(1.08h, 1.00h, 0.88h);
            }
            half3 headroom = saturate(1.0h - col);
            col += glow * half(activeBloom * 0.42f) * (headroom * headroom);
        }

        // --- 4. Converted Headlight Mod (Beam + Ground Reflection + Corona) ---
        if (hasHL) {
            int hlMode = int(u.headlightColorMode + 0.5f);
            half3 hlTint = getHeadlightTint(hlMode);
            half3 headroom = saturate(1.0h - col);

            // A. Proyeksi sorot lampu pada jalan & corona halo di sekitar sumber cahaya
            half skyMask = 1.0h - smoothstep(0.78h, 0.95h, lC);
            half beamGain = half(u.headlightBeam * 0.52f + u.headlightCorona * 0.36f) * skyMask;
            col += scatter * beamGain * (headroom * 0.85h + 0.15h);

            // B. Specular Road & Vehicle Body Reflection (DoHeadLightReflection)
            if (u.headlightSpecular > 0.01f) {
                half roadZone = smoothstep(0.42h, 0.72h, half(uv.y));
                half microSpec = clamp(edgeContrast * 2.2h, 0.0h, 1.0h);
                half scatterLum = getLuma(scatter);
                half specStrength = scatterLum * (0.45h + 0.55h * roadZone) * (0.40h + 0.60h * microSpec);
                col += scatter * specStrength * half(u.headlightSpecular * 0.75f) * headroom;
            }

            // C. Penguatan inti corona lampu utama (DoHeadLightEffect)
            if (u.headlightCorona > 0.01f) {
                half coreMask = smoothstep(0.74h, 0.98h, lC) * skyMask;
                half isRedCore = smoothstep(0.15h, 0.40h, col.r - max(col.g, col.b));
                half3 coreTint = mix(hlTint, half3(1.15h, 0.85h, 0.82h), isRedCore);
                col = mix(col, saturate(col * coreTint + half3(0.06h)), coreMask * half(u.headlightCorona * 0.45f));
            }
        }
    }

    // 5. Character & Object Contour Outline (Sobel Luma + Chroma Anti-Noise)
    if (u.ssaoEnabled > 0.5f && u.outlineEnabled > 0.5f && u.outlineIntensity > 0.01f) {
        float2 oTexel = texel * clamp(u.outlineThickness, 0.5f, 2.5f);
        half3 oL  = colorTex.sample(s, uv + float2(-oTexel.x,  0.0)).rgb;
        half3 oR  = colorTex.sample(s, uv + float2( oTexel.x,  0.0)).rgb;
        half3 oD  = colorTex.sample(s, uv + float2( 0.0, -oTexel.y)).rgb;
        half3 oU  = colorTex.sample(s, uv + float2( 0.0,  oTexel.y)).rgb;
        half3 oNW = colorTex.sample(s, uv + float2(-oTexel.x, -oTexel.y)).rgb;
        half3 oNE = colorTex.sample(s, uv + float2( oTexel.x, -oTexel.y)).rgb;
        half3 oSW = colorTex.sample(s, uv + float2(-oTexel.x,  oTexel.y)).rgb;
        half3 oSE = colorTex.sample(s, uv + float2( oTexel.x,  oTexel.y)).rgb;

        half3 sx = (oNE + 2.0h * oR + oSE) - (oNW + 2.0h * oL + oSW);
        half3 sy = (oSW + 2.0h * oD + oSE) - (oNW + 2.0h * oU + oNE);

        half edgeLuma = length(half2(getLuma(sx), getLuma(sy))) * 0.25h;
        half3 chromaSx = sx - getLuma(sx);
        half3 chromaSy = sy - getLuma(sy);
        half edgeChroma = (length(chromaSx) + length(chromaSy)) * 0.24h;

        half rawEdge = max(edgeLuma, edgeChroma * 1.15h);
        half contour = smoothstep(0.11h, 0.28h, rawEdge);

        half skyGuard = 1.0h - smoothstep(0.76h, 0.93h, lC);
        half outlineAlpha = contour * skyGuard * clamp(half(u.outlineIntensity) * 0.85h, 0.0h, 0.92h);
        col *= (1.0h - outlineAlpha);
    }

    // 6. SSAO Mode: Technicolor 2 & Color Grading
    if (u.ssaoEnabled > 0.5f) {
        if (u.technicolor > 0.01f) {
            half3 rMat = half3(1.03h, -0.02h, -0.01h);
            half3 gMat = half3(-0.02h, 1.04h, -0.02h);
            half3 bMat = half3(-0.01h, -0.02h, 1.05h);
            half3 techCol = half3(dot(col, rMat), dot(col, gMat), dot(col, bMat));
            col = mix(col, saturate(techCol), half(u.technicolor * 0.40f));
        }

        half lum = getLuma(col);
        half maxC = max(col.r, max(col.g, col.b));
        half minC = min(col.r, min(col.g, col.b));
        half curSat = maxC - minC;
        half dynSat = half(u.saturation) + (1.0h - curSat) * (half(u.saturation) - 1.0h) * 0.30h;
        col = mix(half3(lum), col, max(0.0h, dynSat));

        float ssaoCon = (u.amlEnabled > 0.5f) ? mix(1.0f, u.contrast, 0.45f) : u.contrast;
        col = (col - 0.5h) * half(ssaoCon) + 0.5h;
        col = saturate(col);
    }

    // 7. AML Mode & Preset Karakter Warna (ARShade HD / SkyGfx PS2 / SA_DirectX)
    if (u.amlEnabled > 0.5f) {
        half lumAml = getLuma(col);
        half maxAml = max(col.r, max(col.g, col.b));
        half minAml = min(col.r, min(col.g, col.b));
        half satAml = maxAml - minAml;
        half vibBoost = 1.0h + half(u.amlVibrance) * (1.0h - satAml);
        col = mix(half3(lumAml), col, max(0.0h, vibBoost));

        int mode = int(u.presetMode + 0.5f);
        half warm = half(u.amlWarmth);
        half midMask = smoothstep(0.15h, 0.55h, lumAml) * (1.0h - smoothstep(0.65h, 0.95h, lumAml));

        if (mode == 1) {
            half3 shadowTint = half3(0.012h, 0.010h, 0.022h) * (1.0h - smoothstep(0.0h, 0.5h, lumAml));
            col = col * half3(1.04h + warm * 0.10h * midMask,
                              1.00h + warm * 0.03h * midMask,
                              0.93h - warm * 0.05h * midMask) + shadowTint;
            col = (col - 0.5h) * half(u.amlContrast) + 0.5h;
            col = saturate(col);
            col = pow(col, half3(0.98h, 0.99h, 1.02h));
        } else if (mode == 2) {
            half skyBlueMask = smoothstep(0.05h, 0.35h, col.b - max(col.r, col.g));
            col = col * half3(0.98h + warm * 0.05h * midMask,
                              1.00h + warm * 0.02h * midMask,
                              1.03h + 0.05h * skyBlueMask);
            col = (col - 0.5h) * half(u.amlContrast) + 0.5h;
            col = saturate(col);
            half curLum = getLuma(col);
            if (curLum > 0.62h) {
                half excess = curLum - 0.62h;
                half scale = (0.62h + excess / (1.0h + excess * 1.35h)) / max(curLum, 0.001h);
                col *= scale;
            }
        } else {
            col.r *= (1.0h + warm * 0.10h * midMask);
            col.g *= (1.0h + warm * 0.03h * midMask);
            col.b *= (1.0h - warm * 0.03h * midMask + warm * 0.02h * (1.0h - midMask));
            col = (col - 0.5h) * half(u.amlContrast) + 0.5h;
            col = saturate(col);
        }
    }

    // 8. Global Anti-Glare Highlight Compression
    half finalLum = getLuma(col);
    if (finalLum > 0.68h) {
        half over = finalLum - 0.68h;
        half compressedLum = 0.68h + (over / (1.0h + over * 1.15h));
        col *= (compressedLum / max(finalLum, 0.001h));
    }

    // 9. Micro-Debanding Dither
    half dither = half((ign(in.position.xy) - 0.5f) * (1.0f / 255.0f));
    col = saturate(col + dither);

    return half4(col, base.a);
}
)METAL";

static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) return false;

        id<MTLFunction> vs     = [lib newFunctionWithName:@"vs_main"];
        id<MTLFunction> fsAO   = [lib newFunctionWithName:@"fs_ao_pass"];
        id<MTLFunction> fsComp = [lib newFunctionWithName:@"fs_composite_pass"];
        if (!vs || !fsAO || !fsComp) return false;

        Class descCls = objc_getClass("MTLRenderPipelineDescriptor");
        if (!descCls) return false;

        MTLRenderPipelineDescriptor *aoDesc = [[descCls alloc] init];
        aoDesc.vertexFunction = vs;
        aoDesc.fragmentFunction = fsAO;
        aoDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        g_aoPipeline = [device newRenderPipelineStateWithDescriptor:aoDesc error:&err];

        MTLRenderPipelineDescriptor *compDesc = [[descCls alloc] init];
        compDesc.vertexFunction = vs;
        compDesc.fragmentFunction = fsComp;
        compDesc.colorAttachments[0].pixelFormat = format;
        g_compPipeline = [device newRenderPipelineStateWithDescriptor:compDesc error:&err];

        if (!g_aoPipeline || !g_compPipeline) return false;
        g_mtlFormat = format;
        g_rpdCls = objc_getClass("MTLRenderPassDescriptor");
    }

    if (!g_mtlCopyTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h) {
        Class tdCls = objc_getClass("MTLTextureDescriptor");
        if (!tdCls) return false;

        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w/2 height:h/2 mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return true;
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    if ((!g_shaderEnabled && !g_amlEnabled && !g_headlightEnabled) || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    @autoreleasepool {
        id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
        if (!targetTex) return;
        NSUInteger w = targetTex.width;
        NSUInteger h = targetTex.height;

        if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h) || !g_rpdCls) return;

        id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(w,h,1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        [blit endEncoding];

        ShaderUniforms u = {
            g_shaderEnabled ? 1.0f : 0.0f, g_mxaoIntensity, g_mxaoRadius, g_bloomIntensity,
            g_sharpen, g_contrast, g_saturation, g_technicolor,
            g_amlEnabled ? 1.0f : 0.0f, g_amlVibrance, g_amlBloom, g_amlContrast,
            g_amlSharpen, g_amlWarmth, (float)g_presetMode, g_outlineEnabled ? 1.0f : 0.0f,
            g_outlineIntensity, g_outlineThickness, g_headlightEnabled ? 1.0f : 0.0f, g_headlightBeam,
            g_headlightSpread, g_headlightSpecular, g_headlightCorona, (float)g_headlightColorMode,
            (float)w, (float)h, g_ovActive ? 1.0f : 0.0f, g_ovX,
            g_ovY, g_ovW, g_ovH, 0.0f
        };

        bool needHalfRes = (g_shaderEnabled && (g_mxaoIntensity > 0.01f || g_bloomIntensity > 0.01f)) ||
                           (g_amlEnabled && g_amlBloom > 0.01f) ||
                           g_headlightEnabled;

        if (needHalfRes) {
            MTLRenderPassDescriptor *aoRPD = [g_rpdCls renderPassDescriptor];
            aoRPD.colorAttachments[0].texture = g_mtlAOTex;
            aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
            [aoEnc setRenderPipelineState:g_aoPipeline];
            [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
            [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
            [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [aoEnc endEncoding];
        }

        MTLRenderPassDescriptor *compRPD = [g_rpdCls renderPassDescriptor];
        compRPD.colorAttachments[0].texture = targetTex;
        compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
        [compEnc setRenderPipelineState:g_compPipeline];
        [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
        [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [compEnc endEncoding];
    }
}

extern "C" {
    // SSAO + Outline Exports
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)      { g_shaderEnabled = enabled; }
    __attribute__((visibility("default"))) void SetMXAOIntensity(float v)       { g_mxaoIntensity = v; }
    __attribute__((visibility("default"))) void SetMXAORadius(float v)          { g_mxaoRadius = v; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float v)      { g_bloomIntensity = v; }
    __attribute__((visibility("default"))) void SetSharpen(float v)             { g_sharpen = v; }
    __attribute__((visibility("default"))) void SetContrast(float v)            { g_contrast = v; }
    __attribute__((visibility("default"))) void SetSaturation(float v)          { g_saturation = v; }
    __attribute__((visibility("default"))) void SetTechnicolor(float v)         { g_technicolor = v; }
    __attribute__((visibility("default"))) void SetOutlineEnabled(bool enabled)   { g_outlineEnabled = enabled; }
    __attribute__((visibility("default"))) void SetOutlineIntensity(float v)    { g_outlineIntensity = v; }
    __attribute__((visibility("default"))) void SetOutlineThickness(float v)    { g_outlineThickness = v; }
    __attribute__((visibility("default"))) void SetOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }

    // AML Exports
    __attribute__((visibility("default"))) void SetAMLEnabled(bool enabled)       { g_amlEnabled = enabled; }
    __attribute__((visibility("default"))) void SetAMLVibrance(float v)         { g_amlVibrance = v; }
    __attribute__((visibility("default"))) void SetAMLBloom(float v)            { g_amlBloom = v; }
    __attribute__((visibility("default"))) void SetAMLContrast(float v)         { g_amlContrast = v; }
    __attribute__((visibility("default"))) void SetAMLSharpen(float v)          { g_amlSharpen = v; }
    __attribute__((visibility("default"))) void SetAMLWarmth(float v)           { g_amlWarmth = v; }
    __attribute__((visibility("default"))) void SetColorPresetMode(int mode)      { g_presetMode = mode; }
    __attribute__((visibility("default"))) void SetAMLOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }

    // Converted Headlight Mod Exports (net.deprau.headlight -> iOS Metal)
    __attribute__((visibility("default"))) void SetHeadlightEnabled(bool enabled) { g_headlightEnabled = enabled; }
    __attribute__((visibility("default"))) void SetHeadlightBeam(float v)         { g_headlightBeam = v; }
    __attribute__((visibility("default"))) void SetHeadlightSpread(float v)       { g_headlightSpread = v; }
    __attribute__((visibility("default"))) void SetHeadlightSpecular(float v)     { g_headlightSpecular = v; }
    __attribute__((visibility("default"))) void SetHeadlightCorona(float v)       { g_headlightCorona = v; }
    __attribute__((visibility("default"))) void SetHeadlightColorMode(int mode)   { g_headlightColorMode = mode; }

    __attribute__((visibility("default"))) const char* GetAMLDebugInfo(void) {
        const char *modeName = (g_presetMode == 1) ? "SkyGfx PS2" : ((g_presetMode == 2) ? "SA_DirectX" : "ARShade HD");
        snprintf(g_amlDebugBuf, sizeof(g_amlDebugBuf), "Metal: %s | %s | HL: %s",
                 g_mtlDevice ? "AKTIF" : "INIT",
                 modeName,
                 g_headlightEnabled ? "ON" : "OFF");
        return g_amlDebugBuf;
    }
}

static IMP orig_presentDrawable = NULL;
static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
}

__attribute__((constructor))
static void InitGraphicsHooks() {
    @autoreleasepool {
        dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW);
        dlopen("/System/Library/Frameworks/QuartzCore.framework/QuartzCore", RTLD_NOW);
        typedef id<MTLDevice> (*PFN_MTLCreateSystemDefaultDevice)(void);
        PFN_MTLCreateSystemDefaultDevice fnDev = (PFN_MTLCreateSystemDefaultDevice)dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
        if (fnDev) {
            g_mtlDevice = fnDev();
            if (g_mtlDevice) {
                id<MTLCommandQueue> q = [g_mtlDevice newCommandQueue];
                id<MTLCommandBuffer> cb = [q commandBuffer];
                Class cbCls = [cb class];
                if (cbCls) {
                    Method m = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                    if (m) { orig_presentDrawable = method_getImplementation(m); method_setImplementation(m, (IMP)hooked_presentDrawable); }
                }
            }
        }
    }
}
