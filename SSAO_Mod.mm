#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>

// Master & Modul Shaders (Terpadu, bebas duplikasi)
static bool  g_masterEnabled      = false;

// 1. Contact Shadows (PC MXAO) & Optional Outline
static bool  g_mxaoEnabled        = true;
static float g_mxaoIntensity      = 0.95f;
static float g_mxaoRadius         = 1.05f;
static bool  g_outlineEnabled     = false; // Default OFF agar tampilan bersih/natural
static float g_outlineIntensity   = 0.55f;
static float g_outlineThickness   = 1.00f;

// 2. Unified Filmic Color, Bloom & Sharpen
static float g_bloomIntensity     = 0.24f;
static float g_sharpen            = 0.18f;
static float g_contrast           = 1.03f;
static float g_vibrance           = 0.32f;
static float g_warmth             = 0.18f;
static int   g_presetMode         = 0; // 0: ARShade HD (Adem), 1: SkyGfx PS2 (Warm), 2: SA_DirectX (Clear)

// 3. Headlight & Road Specular Shaders
static bool  g_headlightEnabled   = false;
static float g_headlightBeam      = 0.75f;
static float g_headlightSpread    = 0.65f;
static float g_headlightSpecular  = 0.55f;
static float g_headlightCorona    = 0.60f;
static int   g_headlightColorMode = 0; // 0: Xenon HID (6000K), 1: Halogen (3500K), 2: Golden (2800K)

// Area pengecualian jendela menu ImGui
static bool  g_ovActive           = false;
static float g_ovX                = 0.0f;
static float g_ovY                = 0.0f;
static float g_ovW                = 0.0f;
static float g_ovH                = 0.0f;

static char  g_amlDebugBuf[128]   = "Metal Shaders Lite: SIAP";

// 28 float = 112 byte (aligned 16-byte untuk Metal buffer)
struct ShaderUniforms {
    float masterEnabled;
    float mxaoEnabled;
    float mxaoIntensity;
    float mxaoRadius;

    float outlineEnabled;
    float outlineIntensity;
    float outlineThickness;
    float bloomIntensity;

    float sharpen;
    float contrast;
    float vibrance;
    float warmth;

    float presetMode;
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
    float _pad1;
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
    float masterEnabled;
    float mxaoEnabled;
    float mxaoIntensity;
    float mxaoRadius;

    float outlineEnabled;
    float outlineIntensity;
    float outlineThickness;
    float bloomIntensity;

    float sharpen;
    float contrast;
    float vibrance;
    float warmth;

    float presetMode;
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
    float _pad1;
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
    half skyBias = max(0.0h, c.b - c.r) * 0.14h;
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
        return half3(1.06h, 1.00h, 0.88h); // Halogen (3500K Hangat)
    } else if (hlMode == 2) {
        return half3(1.12h, 1.01h, 0.76h); // Golden Foglight (2800K)
    }
    return half3(0.95h, 1.00h, 1.10h);     // Xenon HID (6000K Putih-Biru)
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
    0.34, 0.48, 0.62, 0.76, 0.90, 1.04
};

// Half-Resolution Pass (Unified 6-Pair Loop):
// R = Contact MXAO | GBA = Packed HDR Bloom & Headlight Scatter (* 0.5)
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
    half z0 = getDepthProxy((c0 * 2.0h + cL + cR + cD + cU) * (1.0h / 6.0h));

    float angle = ign(in.position.xy) * 6.2831853f;
    float sA = sin(angle);
    float cA = cos(angle);

    bool doAO      = (u.masterEnabled > 0.5f && u.mxaoEnabled > 0.5f && u.mxaoIntensity > 0.01f && uv.y > 0.04);
    bool doBloom   = (u.masterEnabled > 0.5f && u.bloomIntensity > 0.01f);
    bool doHL      = (u.headlightEnabled > 0.5f);
    bool doScatter = (doBloom || doHL);

    half occSum = 0.0h;
    half weightSum = 0.0h;
    half3 lightScatter = half3(0.0h);

    if (doAO || doScatter) {
        int mode = int(u.presetMode + 0.5f);
        float baseRad = max(2.0, u.mxaoRadius * 11.0 * (u.resY / 1080.0));
        float bloomScale = (mode == 1) ? 1.15 : 1.00;
        if (doHL) bloomScale = max(bloomScale, 1.05 + u.headlightSpread * 0.45);

        half kneeStart = doHL ? 0.68h : 0.74h;
        float roadMask = smoothstep(0.45, 0.82, uv.y);
        float beamDrop = doHL ? (u.headlightSpread * 12.0 * (u.resY / 1080.0) * roadMask) : 0.0;
        half3 hlTint = getHeadlightTint(int(u.headlightColorMode + 0.5f));

        // Satu loop terpadu untuk AO & Bloom/Headlight (hemat bandwidth GPU)
        for (int i = 0; i < 6; i++) {
            float2 dir = kPairDirs[i];
            float2 rotDir = float2(dir.x * cA - dir.y * sA, dir.x * sA + dir.y * cA);
            float2 offset = rotDir * texel * (baseRad * kPairRings[i]);

            float2 uv1 = clamp(uv + offset, float2(0.002), float2(0.998));
            float2 uv2 = clamp(uv - offset, float2(0.002), float2(0.998));

            half3 s1 = colorTex.sample(s, uv1).rgb;
            half3 s2 = colorTex.sample(s, uv2).rgb;

            if (doAO) {
                half dz1 = getDepthProxy(s1) - z0;
                half dz2 = getDepthProxy(s2) - z0;
                half valid1 = 1.0h - smoothstep(0.16h, 0.32h, abs(dz1));
                half valid2 = 1.0h - smoothstep(0.16h, 0.32h, abs(dz2));

                half netRise = max(0.0h, (dz1 * valid1) + (dz2 * valid2));
                half cavityBoost = max(0.0h, min(dz1 * valid1, dz2 * valid2)) * 1.35h;
                half horizonOcc = smoothstep(0.028h, 0.24h, netRise + cavityBoost);

                half falloff = half(1.15f - kPairRings[i] * 0.55f);
                occSum += horizonOcc * falloff;
                weightSum += falloff;
            }

            if (doScatter) {
                half3 b1 = s1;
                half3 b2 = s2;
                if (doHL && beamDrop > 0.1) {
                    float2 shift = float2(0.0, -texel.y * beamDrop * kPairRings[i]);
                    b1 = colorTex.sample(s, clamp(uv + offset * bloomScale + shift, float2(0.002), float2(0.998))).rgb;
                    b2 = colorTex.sample(s, clamp(uv - offset * bloomScale + shift, float2(0.002), float2(0.998))).rgb;
                }

                half l1 = getLuma(b1);
                half l2 = getLuma(b2);
                half k1 = smoothstep(kneeStart, 0.98h, l1);
                half k2 = smoothstep(kneeStart, 0.98h, l2);

                half3 g1 = b1 * (k1 * k1);
                half3 g2 = b2 * (k2 * k2);

                if (doHL) {
                    // Hanya warnai titik lampu terang (bukan langit siang atau lampu rem merah)
                    half isSky1 = smoothstep(0.12h, 0.32h, b1.b - max(b1.r, b1.g)) * smoothstep(0.55h, 0.85h, l1);
                    half isSky2 = smoothstep(0.12h, 0.32h, b2.b - max(b2.r, b2.g)) * smoothstep(0.55h, 0.85h, l2);
                    half isRed1 = smoothstep(0.14h, 0.36h, b1.r - max(b1.g, b1.b));
                    half isRed2 = smoothstep(0.14h, 0.36h, b2.r - max(b2.g, b2.b));

                    half3 t1 = mix(hlTint, half3(1.10h, 0.88h, 0.86h), isRed1);
                    half3 t2 = mix(hlTint, half3(1.10h, 0.88h, 0.86h), isRed2);
                    g1 *= mix(t1, half3(1.0h), isSky1);
                    g2 *= mix(t2, half3(1.0h), isSky2);
                }

                lightScatter += (g1 + g2);
            }
        }
    }

    half ao = 1.0h;
    if (doAO) {
        half rawAO = occSum / max(weightSum, 0.001h);
        rawAO = pow(saturate(rawAO * 1.30h), 1.35h);
        ao = 1.0h - saturate(rawAO * half(u.mxaoIntensity * 0.90f));
    }

    lightScatter *= (0.5h / 12.0h); // Scale 0.5x agar muat HDR di RGBA8Unorm
    return half4(ao, lightScatter.r, lightScatter.g, lightScatter.b);
}

// Full-Resolution Composite Pass:
// Single 3x3 Neighborhood Reuse -> AA + RCAS + Optional Outline + Edge-Aware AO/Bloom/HL + Filmic Grade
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

    // 1x pembacaan 3x3 tetangga (dipakai ulang oleh AA, RCAS, Outline, dan Bilateral AO)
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

    bool masterOn = (u.masterEnabled > 0.5f);

    // 1. Directional Subpixel Anti-Aliasing
    if (masterOn && edgeContrast > 0.14h) {
        half edgeH = abs((lNW + lNE) - (lSW + lSE)) + 2.0h * abs(lU - lD);
        half edgeV = abs((lNW + lSW) - (lNE + lSE)) + 2.0h * abs(lL - lR);
        bool isHoriz = (edgeH >= edgeV);

        float2 subOffset = isHoriz ? float2(0.0, texel.y * 0.42) : float2(texel.x * 0.42, 0.0);
        half3 subA = colorTex.sample(s, uv + subOffset).rgb;
        half3 subB = colorTex.sample(s, uv - subOffset).rgb;
        half3 tent = (2.0h * (nL + nR + nD + nU) + (nNW + nNE + nSW + nSE)) * (1.0h / 12.0h);
        half3 aaTarget = mix(0.5h * (subA + subB), tent, 0.35h);

        half aaStrength = smoothstep(0.14h, 0.48h, edgeContrast) * 0.42h;
        col = mix(col, aaTarget, aaStrength);
    }

    // 2. Gentle RCAS Sharpening (Anti-Ringing)
    if (masterOn && u.sharpen > 0.01f) {
        half rcasMin = min(lC, min(min(lL, lR), min(lD, lU)));
        half rcasMax = max(lC, max(max(lL, lR), max(lD, lU)));
        half amp = sqrt(saturate(min(rcasMin, 1.0h - rcasMax) / max(0.001h, rcasMax)));

        half brightDamp = 1.0h - smoothstep(0.62h, 0.92h, lC);
        half weight = -amp * clamp(half(u.sharpen) * 0.15h * brightDamp, 0.0h, 0.22h);
        col = saturate((col + (nL + nR + nD + nU) * weight) / (1.0h + 4.0h * weight));
    }

    // 3. Optional Silhouette Outline (Zero Extra Texture Reads)
    if (masterOn && u.outlineEnabled > 0.5f && u.outlineIntensity > 0.01f) {
        half3 sx = (nNE + 2.0h * nR + nSE) - (nNW + 2.0h * nL + nSW);
        half3 sy = (nSW + 2.0h * nD + nSE) - (nNW + 2.0h * nU + nNE);
        half edgeLuma = length(half2(getLuma(sx), getLuma(sy))) * 0.25h;
        half contour = smoothstep(0.18h, 0.38h, edgeLuma);
        half skyGuard = 1.0h - smoothstep(0.75h, 0.92h, lC);
        col *= (1.0h - contour * skyGuard * clamp(half(u.outlineIntensity) * 0.75h, 0.0h, 0.85h));
    }

    // 4. Edge-Aware MXAO + Soft HDR Bloom + Headlight Projection
    bool hasAO    = (masterOn && u.mxaoEnabled > 0.5f && u.mxaoIntensity > 0.01f);
    bool hasBloom = (masterOn && u.bloomIntensity > 0.01f);
    bool hasHL    = (u.headlightEnabled > 0.5f);

    if (hasAO || hasBloom || hasHL) {
        float2 halfTexel = texel * 1.25;
        half4 aux0 = aoTex.sample(s, uv + float2(-halfTexel.x, -halfTexel.y));
        half4 aux1 = aoTex.sample(s, uv + float2( halfTexel.x, -halfTexel.y));
        half4 aux2 = aoTex.sample(s, uv + float2(-halfTexel.x,  halfTexel.y));
        half4 aux3 = aoTex.sample(s, uv + float2( halfTexel.x,  halfTexel.y));

        if (hasAO) {
            // Pakai ulang luma 3x3 yang sudah ada (tanpa extra texture reads)
            half w0 = exp(-abs(lNW - lC) * 14.0h);
            half w1 = exp(-abs(lNE - lC) * 14.0h);
            half w2 = exp(-abs(lSW - lC) * 14.0h);
            half w3 = exp(-abs(lSE - lC) * 14.0h);
            half wTot = max(w0 + w1 + w2 + w3, 0.001h);

            half bilateralAO = (aux0.r * w0 + aux1.r * w1 + aux2.r * w2 + aux3.r * w3) / wTot;
            half skyProtect = 1.0h - smoothstep(0.74h, 0.92h, lC);
            col *= mix(1.0h, bilateralAO, 0.90h * skyProtect);
        }

        // Unpack scatter (* 2.0h)
        half3 scatter = 0.5h * (aux0.gba + aux1.gba + aux2.gba + aux3.gba);
        half3 headroom = saturate(1.0h - col);

        if (hasBloom) {
            half3 glow = scatter;
            if (int(u.presetMode + 0.5f) == 1) {
                glow *= half3(1.06h, 1.00h, 0.90h);
            }
            col += glow * half(u.bloomIntensity * 0.45f) * (headroom * headroom);
        }

        if (hasHL) {
            int hlMode = int(u.headlightColorMode + 0.5f);
            half3 hlTint = getHeadlightTint(hlMode);
            half skyMask = 1.0h - smoothstep(0.76h, 0.94h, lC);

            // A. Proyeksi cahaya lampu & corona halo lembut
            half beamGain = half(u.headlightBeam * 0.45f + u.headlightCorona * 0.30f) * skyMask;
            col += scatter * beamGain * (headroom * 0.85h + 0.15h);

            // B. Specular jalan aspal & bodi kendaraan
            if (u.headlightSpecular > 0.01f) {
                half roadZone = smoothstep(0.45h, 0.78h, half(uv.y));
                half microSpec = clamp(edgeContrast * 2.0h, 0.0h, 1.0h);
                half specStrength = getLuma(scatter) * (0.35h + 0.65h * roadZone) * (0.35h + 0.65h * microSpec);
                col += scatter * specStrength * half(u.headlightSpecular * 0.65f) * headroom;
            }

            // C. Inti lampu utama (tidak menyentuh langit siang)
            if (u.headlightCorona > 0.01f) {
                half isBlueSky = smoothstep(0.12h, 0.30h, col.b - max(col.r, col.g));
                half coreMask = smoothstep(0.78h, 0.98h, lC) * skyMask * (1.0h - isBlueSky);
                half isRedCore = smoothstep(0.15h, 0.40h, col.r - max(col.g, col.b));
                half3 coreTint = mix(hlTint, half3(1.12h, 0.88h, 0.85h), isRedCore);
                col = mix(col, saturate(col * coreTint + half3(0.04h)), coreMask * half(u.headlightCorona * 0.40f));
            }
        }
    }

    // 5. Unified Filmic Color & Atmosphere (Single Pass - Adem & Natural)
    if (masterOn) {
        half lum = getLuma(col);
        half sat = max(col.r, max(col.g, col.b)) - min(col.r, min(col.g, col.b));

        // Natural Vibrance (menjaga warna kulit & langit tetap lembut)
        half vibBoost = 1.0h + half(u.vibrance) * (1.0h - sat) * 0.85h;
        col = mix(half3(lum), col, clamp(vibBoost, 0.5h, 1.45h));

        int mode = int(u.presetMode + 0.5f);
        half warm = half(u.warmth);
        half midMask = smoothstep(0.15h, 0.55h, lum) * (1.0h - smoothstep(0.65h, 0.95h, lum));

        if (mode == 1) {
            // SkyGfx PS2: Radiosity sore hangat & bayangan ungu lembut
            half3 shadowTint = half3(0.010h, 0.008h, 0.018h) * (1.0h - smoothstep(0.0h, 0.48h, lum));
            col = col * half3(1.03h + warm * 0.09h * midMask,
                              1.00h + warm * 0.03h * midMask,
                              0.94h - warm * 0.04h * midMask) + shadowTint;
        } else if (mode == 2) {
            // SA_DirectX: Siang bersih & atmosfer langit jernih
            half skyBlueMask = smoothstep(0.06h, 0.35h, col.b - max(col.r, col.g));
            col = col * half3(0.99h + warm * 0.04h * midMask,
                              1.00h + warm * 0.02h * midMask,
                              1.02h + 0.04h * skyBlueMask);
        } else {
            // ARShade HD (Adem): Seimbang, sejuk di bayangan, hangat lembut di cahaya
            col.r *= (1.0h + warm * 0.07h * midMask);
            col.g *= (1.0h + warm * 0.02h * midMask);
            col.b *= (1.0h - warm * 0.02h * midMask + warm * 0.02h * (1.0h - midMask));
        }

        // Soft S-Curve Contrast (tidak menghitamkan bayangan)
        col = saturate((col - 0.5h) * half(u.contrast) + 0.5h);
    }

    // 6. ACES-Inspired Highlight Roll-Off (Anti-Silau)
    half finalLum = getLuma(col);
    if (finalLum > 0.70h) {
        half over = finalLum - 0.70h;
        half compressedLum = 0.70h + (over / (1.0h + over * 1.10h));
        col *= (compressedLum / max(finalLum, 0.001h));
    }

    // 7. Micro-Debanding Dither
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

        NSUInteger hw = (w / 2 > 1) ? (w / 2) : 1;
        NSUInteger hh = (h / 2 > 1) ? (h / 2) : 1;
        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:hw height:hh mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }
    return true;
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    if ((!g_masterEnabled && !g_headlightEnabled) || !cmdBuf || !drawable) return;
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
            g_masterEnabled ? 1.0f : 0.0f,
            g_mxaoEnabled ? 1.0f : 0.0f,
            g_mxaoIntensity,
            g_mxaoRadius,

            g_outlineEnabled ? 1.0f : 0.0f,
            g_outlineIntensity,
            g_outlineThickness,
            g_bloomIntensity,

            g_sharpen,
            g_contrast,
            g_vibrance,
            g_warmth,

            (float)g_presetMode,
            g_headlightEnabled ? 1.0f : 0.0f,
            g_headlightBeam,
            g_headlightSpread,

            g_headlightSpecular,
            g_headlightCorona,
            (float)g_headlightColorMode,
            (float)w,

            (float)h,
            g_ovActive ? 1.0f : 0.0f,
            g_ovX,
            g_ovY,

            g_ovW,
            g_ovH,
            0.0f,
            0.0f
        };

        bool needHalfRes = (g_masterEnabled && ((g_mxaoEnabled && g_mxaoIntensity > 0.01f) || g_bloomIntensity > 0.01f)) ||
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
    // Unified Exports (Kompatibel penuh dengan versi sebelumnya)
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled)      { g_masterEnabled = enabled; }
    __attribute__((visibility("default"))) void SetAMLEnabled(bool enabled)       { g_masterEnabled = enabled; }

    __attribute__((visibility("default"))) void SetMXAOEnabled(bool enabled)      { g_mxaoEnabled = enabled; }
    __attribute__((visibility("default"))) void SetMXAOIntensity(float v)       { g_mxaoIntensity = v; }
    __attribute__((visibility("default"))) void SetMXAORadius(float v)          { g_mxaoRadius = v; }

    __attribute__((visibility("default"))) void SetOutlineEnabled(bool enabled)   { g_outlineEnabled = enabled; }
    __attribute__((visibility("default"))) void SetOutlineIntensity(float v)    { g_outlineIntensity = v; }
    __attribute__((visibility("default"))) void SetOutlineThickness(float v)    { g_outlineThickness = v; }

    __attribute__((visibility("default"))) void SetBloomIntensity(float v)      { g_bloomIntensity = v; }
    __attribute__((visibility("default"))) void SetAMLBloom(float v)            { g_bloomIntensity = v; }

    __attribute__((visibility("default"))) void SetSharpen(float v)             { g_sharpen = v; }
    __attribute__((visibility("default"))) void SetAMLSharpen(float v)          { g_sharpen = v; }

    __attribute__((visibility("default"))) void SetContrast(float v)            { g_contrast = v; }
    __attribute__((visibility("default"))) void SetAMLContrast(float v)         { g_contrast = v; }

    __attribute__((visibility("default"))) void SetSaturation(float v)          { g_vibrance = (v - 1.0f); }
    __attribute__((visibility("default"))) void SetAMLVibrance(float v)         { g_vibrance = v; }
    __attribute__((visibility("default"))) void SetAMLWarmth(float v)           { g_warmth = v; }
    __attribute__((visibility("default"))) void SetTechnicolor(float v)         { (void)v; }
    __attribute__((visibility("default"))) void SetColorPresetMode(int mode)      { g_presetMode = mode; }

    __attribute__((visibility("default"))) void SetOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }
    __attribute__((visibility("default"))) void SetAMLOverlayRect(bool a, float x, float y, float w, float h) {
        g_ovActive = a; g_ovX = x; g_ovY = y; g_ovW = w; g_ovH = h;
    }

    // Headlight Exports
    __attribute__((visibility("default"))) void SetHeadlightEnabled(bool enabled) { g_headlightEnabled = enabled; }
    __attribute__((visibility("default"))) void SetHeadlightBeam(float v)         { g_headlightBeam = v; }
    __attribute__((visibility("default"))) void SetHeadlightSpread(float v)       { g_headlightSpread = v; }
    __attribute__((visibility("default"))) void SetHeadlightSpecular(float v)     { g_headlightSpecular = v; }
    __attribute__((visibility("default"))) void SetHeadlightCorona(float v)       { g_headlightCorona = v; }
    __attribute__((visibility("default"))) void SetHeadlightColorMode(int mode)   { g_headlightColorMode = mode; }

    __attribute__((visibility("default"))) const char* GetAMLDebugInfo(void) {
        const char *modeName = (g_presetMode == 1) ? "SkyGfx PS2" : ((g_presetMode == 2) ? "SA_DirectX" : "ARShade Adem");
        snprintf(g_amlDebugBuf, sizeof(g_amlDebugBuf), "Metal Lite: %s | %s | HL: %s",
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
