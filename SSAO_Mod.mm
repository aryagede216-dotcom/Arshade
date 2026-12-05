#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdio.h>
#include <time.h>

// ============================================================================
// State & Uniforms
// ============================================================================
static bool  g_shaderEnabled       = false;
static float g_aoIntensity         = 1.15f;
static float g_aoRadius            = 0.95f;
static float g_bloomIntensity      = 0.45f;
static float g_anamorphicIntensity = 0.00f;
static float g_godraysIntensity    = 0.00f;
static float g_sunX                = 0.50f;
static float g_sunY                = 0.22f;
static float g_sunVis              = 0.00f;
static float g_wetIntensity        = 0.00f;
static float g_tiltShiftIntensity  = 0.00f;
static float g_caIntensity         = 0.00f;
static float g_grainIntensity      = 0.00f;
static float g_timeSec             = 0.00f;
static float g_levelsBlack         = 0.02f;
static float g_levelsWhite         = 0.98f;
static float g_ps2Intensity        = 0.00f;
static float g_gradingIntensity    = 0.65f;
static float g_saturation          = 1.08f;
static float g_vignette            = 0.22f;
static float g_sharpness           = 0.28f;
static float g_tonemap             = 0.32f;
static float g_motionBlur          = 0.40f;
static float g_velX                = 0.00f;
static float g_velY                = 0.00f;
static float g_speedFactor         = 0.00f;
static float g_fxaaStrength        = 0.75f;
static float g_colormodIntensity   = 0.65f;
static float g_colormodVibrance    = 0.35f;
static float g_colormodTemp        = 0.10f;

// 3D Camera State (untuk Wet Asphalt Raycast & Proyeksi 3D)
static float g_camPosX = 0.0f, g_camPosY = 0.0f, g_camPosZ = 10.0f;
static float g_camFwdX = 0.0f, g_camFwdY = 1.0f, g_camFwdZ = 0.0f;
static float g_camUpX  = 0.0f, g_camUpY  = 0.0f, g_camUpZ  = 1.0f;

static volatile int g_drawnFrames = 0;
static int  g_lastW = 0;
static int  g_lastH = 0;
static char g_statusStr[64]    = "Siap";
static char g_debugBuffer[256] = "";

// 40 float = 160 byte (16-byte aligned untuk Metal constant buffer)
struct ShaderUniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float anamorphicIntensity;
    float godraysIntensity;
    float sunX;
    float sunY;
    float sunVis;
    float wetIntensity;
    float tiltShiftIntensity;
    float caIntensity;
    float grainIntensity;
    float timeSec;
    float levelsBlack;
    float levelsWhite;
    float ps2Intensity;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float motionBlur;
    float velX;
    float velY;
    float speedFactor;
    float fxaaStrength;
    float colormodIntensity;
    float colormodVibrance;
    float colormodTemp;
    float camPosX;
    float camPosY;
    float camPosZ;
    float camFwdX;
    float camFwdY;
    float camFwdZ;
    float camUpX;
    float camUpY;
    float camUpZ;
};

static id<MTLDevice>              g_mtlDevice    = nil;
static id<MTLRenderPipelineState> g_aoPipeline   = nil;
static id<MTLRenderPipelineState> g_compPipeline = nil;
static MTLPixelFormat             g_mtlFormat    = MTLPixelFormatInvalid;
static id<MTLTexture>             g_mtlCopyTex   = nil;
static id<MTLTexture>             g_mtlPrevTex   = nil;
static id<MTLTexture>             g_mtlAOTex     = nil;
static NSUInteger                 g_mtlW         = 0;
static NSUInteger                 g_mtlH         = 0;
static bool                       g_hasPrevFrame = false;
static double                     g_startTime    = 0.0;

// ============================================================================
// Metal Shader (Hybrid 2D AO + 3D World-Space Effects, FP16 Optimized)
// ============================================================================
static const char kMetalShaderCStr[] = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float aoIntensity;
    float aoRadius;
    float bloomIntensity;
    float anamorphicIntensity;
    float godraysIntensity;
    float sunX;
    float sunY;
    float sunVis;
    float wetIntensity;
    float tiltShiftIntensity;
    float caIntensity;
    float grainIntensity;
    float timeSec;
    float levelsBlack;
    float levelsWhite;
    float ps2Intensity;
    float gradingIntensity;
    float resX;
    float resY;
    float saturation;
    float vignette;
    float sharpness;
    float tonemap;
    float motionBlur;
    float velX;
    float velY;
    float speedFactor;
    float fxaaStrength;
    float colormodIntensity;
    float colormodVibrance;
    float colormodTemp;
    float camPosX;
    float camPosY;
    float camPosZ;
    float camFwdX;
    float camFwdY;
    float camFwdZ;
    float camUpX;
    float camUpY;
    float camUpZ;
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
    return dot(c, half3(0.299h, 0.587h, 0.114h));
}

inline float ignNoise(float2 pos) {
    return fract(52.9829189 * fract(dot(pos, float2(0.06711056, 0.00583715))));
}

inline half3 acesFilm(half3 x) {
    return saturate((x * (2.51h * x + 0.03h)) / (x * (2.43h * x + 0.59h) + 0.14h));
}

// Deteksi tepi teks/ikon HUD 1-piksel super tajam (dipanggil sekali per piksel)
inline bool detectHUDCenter(texture2d<half> tex, sampler s, float2 uv, float2 texel, half cLuma) {
    half nL = getLuma(tex.sample(s, uv + float2(-texel.x, 0.0)).rgb);
    half nR = getLuma(tex.sample(s, uv + float2( texel.x, 0.0)).rgb);
    half nD = getLuma(tex.sample(s, uv + float2(0.0, -texel.y)).rgb);
    half nU = getLuma(tex.sample(s, uv + float2(0.0,  texel.y)).rgb);
    bool horzStroke = (abs(nL - cLuma) > 0.58h && abs(nR - cLuma) > 0.58h);
    bool vertStroke = (abs(nD - cLuma) > 0.58h && abs(nU - cLuma) > 0.58h);
    half maxJump = max(max(abs(nL - cLuma), abs(nR - cLuma)), max(abs(nD - cLuma), abs(nU - cLuma)));
    return (horzStroke || vertStroke || maxJump > 0.72h);
}

// FXAA 3.11 Lite FP16
inline half3 applyFXAA(texture2d<half> tex, sampler s, float2 uv, float2 texel, half3 centerCol, float strength) {
    half lumaM  = getLuma(centerCol);
    half lumaNW = getLuma(tex.sample(s, uv + float2(-texel.x, -texel.y)).rgb);
    half lumaNE = getLuma(tex.sample(s, uv + float2( texel.x, -texel.y)).rgb);
    half lumaSW = getLuma(tex.sample(s, uv + float2(-texel.x,  texel.y)).rgb);
    half lumaSE = getLuma(tex.sample(s, uv + float2( texel.x,  texel.y)).rgb);

    half lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    half lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    half lumaRange = lumaMax - lumaMin;

    if (lumaRange < max(0.0312h, lumaMax * 0.125h)) {
        return centerCol;
    }

    float2 dir;
    dir.x = -float((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  float((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float dirReduce = max(float(lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, float2(-8.0), float2(8.0)) * texel;

    half3 rgbA = 0.5h * (
        tex.sample(s, clamp(uv + dir * (1.0 / 3.0 - 0.5), float2(0.001), float2(0.999))).rgb +
        tex.sample(s, clamp(uv + dir * (2.0 / 3.0 - 0.5), float2(0.001), float2(0.999))).rgb
    );

    half3 rgbB = rgbA * 0.5h + 0.25h * (
        tex.sample(s, clamp(uv + dir * -0.5, float2(0.001), float2(0.999))).rgb +
        tex.sample(s, clamp(uv + dir *  0.5, float2(0.001), float2(0.999))).rgb
    );

    half lumaB = getLuma(rgbB);
    half3 aaCol = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
    return mix(centerCol, aaCol, half(saturate(strength)));
}

// ColorMod GTA SA PC
inline half3 applyColorMod(half3 col, float intensity, float vibrance, float temp) {
    half3 res = col;

    if (abs(vibrance) > 0.005) {
        half luma = getLuma(res);
        half maxC = max(res.r, max(res.g, res.b));
        half minC = min(res.r, min(res.g, res.b));
        half sat  = maxC - minC;
        res = mix(half3(luma), res, 1.0h + half(vibrance) * (1.0h - sat));
    }

    if (abs(temp) > 0.005) {
        half t = half(clamp(temp, -1.0, 1.0));
        half3 warmCool = half3(1.0h + 0.14h * t, 1.0h + 0.02h * t, 1.0h - 0.15h * t);
        half lumaBefore = getLuma(res);
        res *= warmCool;
        half lumaAfter = max(getLuma(res), 0.001h);
        res *= (lumaBefore / lumaAfter);
    }

    if (intensity > 0.005) {
        half k = half(saturate(intensity));
        half3 gammaCol = pow(max(res, half3(0.0001h)), half3(1.0h + 0.14h * k));
        half3 sCurve = gammaCol * gammaCol * (3.0h - 2.0h * gammaCol);
        half3 modCol = mix(gammaCol, sCurve, 0.38h * k);

        half l = getLuma(modCol);
        half3 splitTint = mix(half3(0.95h, 0.99h, 1.05h), half3(1.05h, 1.01h, 0.94h), smoothstep(0.2h, 0.8h, l));
        modCol *= mix(half3(1.0h), splitTint, 0.45h * k);
        res = mix(res, saturate(modCol), k);
    }

    return saturate(res);
}

// PASS 1: 2D Screen-Space Luminance Ambient Occlusion (Half-Res, Aman untuk Langit)
fragment half4 fs_ao_pass(VertexOut in [[stage_in]],
                          texture2d<half> colorTex [[texture(0)]],
                          constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    half centerLuma = getLuma(colorTex.sample(s, uv).rgb);
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));

    half isHUD = detectHUDCenter(colorTex, s, uv, texel, centerLuma) ? 1.0h : 0.0h;
    if (isHUD > 0.5h || u.aoIntensity <= 0.01) {
        return half4(0.0h, centerLuma, isHUD, 1.0h);
    }

    float scale = max(u.resY, 1.0) / 1080.0;
    float baseRadius = max(4.0, u.aoRadius * 20.0 * scale);
    half normFactor = 1.0h / max(centerLuma + 0.16h, 0.24h);
    float angle0 = ignNoise(in.position.xy) * 6.2831853;

    half totalAO = 0.0h;
    for (int i = 0; i < 12; i++) {
        float fi = float(i);
        float r = sqrt((fi + 0.5) / 12.0);
        float th = fi * 2.3999632 + angle0;
        float2 offs = float2(cos(th), sin(th)) * r;
        float2 sUV = clamp(uv + offs * texel * baseRadius, float2(0.002), float2(0.998));

        half sLuma = getLuma(colorTex.sample(s, sUV).rgb);
        half diff = (sLuma - centerLuma) * normFactor;
        if (diff > 0.025h) {
            half w = smoothstep(0.025h, 0.48h, diff) * (1.0h - smoothstep(0.58h, 1.25h, diff));
            totalAO += w * half(1.0 - 0.5 * r);
        }
    }

    totalAO = (totalAO / 12.0h) * half(u.aoIntensity * 1.25);
    half horizonFade = half(smoothstep(0.14, 0.48, uv.y));
    half occlusion = clamp(totalAO * horizonFade, 0.0h, 0.68h);
    return half4(occlusion, centerLuma, isHUD, 1.0h);
}

// PASS 2: Komposit Utama (Hybrid 2D + 3D World-Space, Ringan FP16)
fragment half4 fs_composite_pass(VertexOut in [[stage_in]],
                                 texture2d<half> colorTex [[texture(0)]],
                                 texture2d<half> aoTex [[texture(1)]],
                                 texture2d<half> prevTex [[texture(2)]],
                                 constant Uniforms& u [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    float2 uv = in.uv;
    float2 texel = float2(1.0 / max(u.resX, 1.0), 1.0 / max(u.resY, 1.0));
    float aspect = u.resX / max(u.resY, 1.0);
    float scale = max(u.resY, 1.0) / 1080.0;

    half4 base = colorTex.sample(s, uv);
    half baseLuma = getLuma(base.rgb);
    bool useAO = (u.aoIntensity > 0.01);

    half4 aoC = half4(0.0h);
    bool centerIsHUD = false;
    if (useAO) {
        aoC = aoTex.sample(s, uv);
        centerIsHUD = (aoC.b > 0.35h);
    } else {
        centerIsHUD = detectHUDCenter(colorTex, s, uv, texel, baseLuma);
    }

    if (centerIsHUD) return base;

    // 1. FXAA Anti-Aliasing
    half3 col = (u.fxaaStrength > 0.01)
              ? applyFXAA(colorTex, s, uv, texel, base.rgb, u.fxaaStrength)
              : base.rgb;
    float noise = ignNoise(in.position.xy);

    // 2. Chromatic Aberration (Lensa RGB Radial + Boost Kecepatan)
    if (u.caIntensity > 0.005) {
        float2 radial = uv - 0.5;
        float r2 = dot(radial, radial);
        float speedBoost = 1.0 + u.speedFactor * 0.85;
        float caAmt = u.caIntensity * speedBoost * r2 * 0.042;
        if (caAmt > 0.0001) {
            float2 uvR = clamp(uv + radial * caAmt, float2(0.002), float2(0.998));
            float2 uvB = clamp(uv - radial * caAmt, float2(0.002), float2(0.998));
            half3 cR = colorTex.sample(s, uvR).rgb;
            half3 cB = colorTex.sample(s, uvB).rgb;
            if (abs(getLuma(cR) - baseLuma) < 0.65h) col.r = cR.r;
            if (abs(getLuma(cB) - baseLuma) < 0.65h) col.b = cB.b;
        }
    }

    // 3. Tilt-Shift Bokeh (Blur Sinematik Tepi Atas-Bawah)
    if (u.tiltShiftIntensity > 0.01) {
        float edgeDist = abs(uv.y - 0.5);
        float tsMask = smoothstep(0.14, 0.46, edgeDist);
        if (tsMask > 0.02) {
            constexpr float2 tsDirs[8] = {
                float2(1.0, 0.0), float2(-1.0, 0.0),
                float2(0.7071, 0.7071), float2(-0.7071, 0.7071),
                float2(0.7071, -0.7071), float2(-0.7071, -0.7071),
                float2(0.0, 1.0), float2(0.0, -1.0)
            };
            float rad = tsMask * u.tiltShiftIntensity * 16.0 * scale;
            float ang = noise * 6.2831853;
            float cs = cos(ang), sn = sin(ang);
            half3 tsAcc = col;
            half tsW = 1.0h;
            for (int i = 0; i < 8; i++) {
                float2 d = float2(tsDirs[i].x * cs - tsDirs[i].y * sn,
                                  tsDirs[i].x * sn + tsDirs[i].y * cs);
                float2 sUV = clamp(uv + d * texel * rad, float2(0.002), float2(0.998));
                half3 sc = colorTex.sample(s, sUV).rgb;
                if (abs(getLuma(sc) - baseLuma) < 0.68h) {
                    tsAcc += sc;
                    tsW += 1.0h;
                }
            }
            col = tsAcc / tsW;
        }
    }

    // 4. Smooth Camera & Speed Motion Blur
    if (u.motionBlur > 0.01) {
        float2 centerDir = uv - 0.5;
        float dist = length(centerDir);
        float radialMask = smoothstep(0.14, 0.85, dist);

        float2 rawVec = float2(u.velX, u.velY) * 0.038
                      + centerDir * (u.speedFactor * 0.068 * radialMask);
        rawVec *= u.motionBlur;

        float rawLen = length(rawVec);
        float maxLen = 0.072;
        float compLen = (rawLen > 1e-5) ? (rawLen / (1.0 + rawLen / maxLen)) : 0.0;
        float2 blurVec = (rawLen > 1e-5) ? (rawVec * (compLen / rawLen)) : float2(0.0);

        if (compLen > 0.0009) {
            half3 mbAccum = col;
            half mbWeight = 1.0h;
            float jitter = noise - 0.5;

            for (int i = 1; i <= 8; i++) {
                float t = (float(i) + jitter * 0.75) / 8.5;
                float2 sUV = clamp(uv - blurVec * t, float2(0.002), float2(0.998));
                half3 sc = colorTex.sample(s, sUV).rgb;
                if (abs(getLuma(sc) - baseLuma) < 0.72h) {
                    half w = half(0.5 + 0.5 * cos(t * 3.14159265));
                    mbAccum += sc * w;
                    mbWeight += w;
                }
            }
            col = mbAccum / mbWeight;

            float2 prevUV = clamp(uv - blurVec * 0.40, float2(0.002), float2(0.998));
            half3 prevCol = prevTex.sample(s, prevUV).rgb;
            if (abs(getLuma(prevCol) - baseLuma) < 0.72h) {
                half motionMask = saturate(half(compLen * 24.0));
                half temporalWeight = saturate(half(u.motionBlur * 0.25) * motionMask);
                col = mix(col, prevCol, temporalWeight);
            }
        }
    }

    // 5. Bilateral 2D Screen-Space Ambient Occlusion
    if (useAO) {
        constexpr float2 o4[4] = { float2(2.5, 0.0), float2(-2.5, 0.0), float2(0.0, 2.5), float2(0.0, -2.5) };
        half ao = aoC.r;
        half wsum = 1.0h;
        for (int i = 0; i < 4; i++) {
            half4 a = aoTex.sample(s, uv + o4[i] * texel);
            half w = (a.b > 0.35h) ? 0.0h : exp(-abs(a.g - aoC.g) * 14.0h);
            ao += a.r * w;
            wsum += w;
        }
        col *= (1.0h - ao / wsum);
    }

    // 6. 3D World-Space Wet Asphalt Sheen (Proyeksi Sinar Kamera ke Bidang Jalan 3D)
    if (u.wetIntensity > 0.01) {
        float3 camFwd = normalize(float3(u.camFwdX, u.camFwdY, u.camFwdZ));
        float3 camUpIn = float3(u.camUpX, u.camUpY, u.camUpZ);
        float3 camRight = normalize(cross(camFwd, camUpIn));
        float3 camUp = cross(camRight, camFwd);

        constexpr float tanHalfFov = 0.62;
        float ndcX = (uv.x * 2.0 - 1.0) * aspect * tanHalfFov;
        float ndcY = (1.0 - uv.y * 2.0) * tanHalfFov;
        float3 rayDir = normalize(camFwd + camRight * ndcX + camUp * ndcY);

        // Hanya aktif jika sinar 3D mengarah ke permukaan tanah (-Z di GTA SA)
        if (rayDir.z < -0.025) {
            float groundDist = clamp(1.85 / (-rayDir.z), 1.0, 90.0);
            float distFade = 1.0 - smoothstep(16.0, 82.0, groundDist);

            // Koordinat 3D dunia nyata agar genangan terkunci di jalan saat mobil melaju
            float2 worldXY = float2(u.camPosX, u.camPosY) + rayDir.xy * groundDist;
            float p1 = sin(worldXY.x * 0.24 + sin(worldXY.y * 0.19) * 1.4);
            float p2 = cos(worldXY.y * 0.26 - cos(worldXY.x * 0.17) * 1.4);
            float puddleMask = smoothstep(-0.20, 0.55, (p1 + p2) * 0.5);

            // Cek saturasi rendah (aspal/beton)
            half maxC = max(col.r, max(col.g, col.b));
            half minC = min(col.r, min(col.g, col.b));
            half neutralMat = 1.0h - smoothstep(0.14h, 0.42h, maxC - minC);

            // Vektor pantulan 3D ke langit/lampu atas
            float3 reflDir = float3(rayDir.x, rayDir.y, -rayDir.z);
            float denom = max(dot(reflDir, camFwd), 0.15);
            float rNdcX = dot(reflDir, camRight) / (denom * aspect * tanHalfFov);
            float rNdcY = dot(reflDir, camUp) / (denom * tanHalfFov);
            float2 reflUV = clamp(float2(rNdcX * 0.5 + 0.5, 0.5 - rNdcY * 0.5), float2(0.004), float2(0.996));

            half3 reflCol = colorTex.sample(s, reflUV).rgb;
            half fresnel = half(pow(1.0 - saturate(-rayDir.z), 2.5));
            half wetMask = half(distFade * puddleMask * u.wetIntensity) * neutralMat * (0.28h + 0.72h * fresnel);

            col = mix(col, max(col * 0.88h, reflCol * 1.22h), saturate(wetMask * 0.72h));
        }
    }

    // 7. Adaptive Sharpen (Setelah FXAA agar halus tapi tajam)
    if (u.sharpness > 0.01) {
        half3 nL = colorTex.sample(s, uv + float2(-texel.x, 0.0)).rgb;
        half3 nR = colorTex.sample(s, uv + float2( texel.x, 0.0)).rgb;
        half3 nD = colorTex.sample(s, uv + float2(0.0, -texel.y)).rgb;
        half3 nU = colorTex.sample(s, uv + float2(0.0,  texel.y)).rgb;
        half3 blur = 0.25h * (nL + nR + nD + nU);
        half edgeMag = abs(getLuma(col) - getLuma(blur));
        // Redam sharpen pada tepi kontras ekstrem agar tidak menimbulkan gerigi ulang
        half edgeGuard = 1.0h - smoothstep(0.12h, 0.35h, edgeMag);
        half3 detail = clamp(col - blur, -0.14h, 0.14h);
        col += detail * half(u.sharpness * 1.05) * edgeGuard;
    }

    // 8. Smooth 12-Tap Dual-Ring Bloom
    if (u.bloomIntensity > 0.01) {
        constexpr float2 dirsInner[4] = {
            float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0)
        };
        constexpr float2 dirsOuter[8] = {
            float2(0.7071, 0.7071), float2(-0.7071, 0.7071),
            float2(0.7071, -0.7071), float2(-0.7071, -0.7071),
            float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0)
        };
        float r1 = 6.0 * scale;
        float r2 = 16.0 * scale;
        half3 acc = half3(0.0h);
        for (int i = 0; i < 4; i++) {
            float2 uv1 = clamp(uv + dirsInner[i] * r1 * texel, float2(0.002), float2(0.998));
            half3 c1 = colorTex.sample(s, uv1).rgb;
            half l1 = getLuma(c1);
            half w1 = smoothstep(0.60h, 0.94h, l1);
            acc += c1 * w1 * w1;
        }
        for (int i = 0; i < 8; i++) {
            float2 uv2 = clamp(uv + dirsOuter[i] * r2 * texel, float2(0.002), float2(0.998));
            half3 c2 = colorTex.sample(s, uv2).rgb;
            half l2 = getLuma(c2);
            half w2 = smoothstep(0.60h, 0.94h, l2);
            acc += c2 * w2 * w2 * 0.75h;
        }
        col += (acc / 8.5h) * half(u.bloomIntensity * 1.15);
    }

    // 9. Anamorphic Glare (8-Tap Smooth Horizontal Headlight Streak)
    if (u.anamorphicIntensity > 0.01) {
        constexpr float anamOffsets[8] = { -1.0, -0.72, -0.45, -0.18, 0.18, 0.45, 0.72, 1.0 };
        float streakW = 72.0 * scale;
        half3 anamAcc = half3(0.0h);
        for (int i = 0; i < 8; i++) {
            float2 sUV = clamp(float2(uv.x + anamOffsets[i] * streakW * texel.x, uv.y), float2(0.002), float2(0.998));
            half3 sc = colorTex.sample(s, sUV).rgb;
            half sl = getLuma(sc);
            half w = half(1.0 - abs(anamOffsets[i]) * 0.55);
            half bright = smoothstep(0.64h, 0.95h, sl);
            anamAcc += sc * bright * bright * w;
        }
        half3 anamTint = half3(0.86h, 0.96h, 1.14h);
        col += (anamAcc / 4.2h) * anamTint * half(u.anamorphicIntensity * 1.25);
    }

    // 10. 3D-Projected Volumetric God Rays / Sun Shafts
    if (u.godraysIntensity > 0.01 && u.sunVis > 0.01) {
        float2 sunPos = float2(u.sunX, u.sunY);
        float2 deltaUV = (uv - sunPos) * (0.55 / 10.0);
        float2 curUV = uv;
        float decay = 1.0;
        half3 rayAcc = half3(0.0h);
        for (int i = 0; i < 10; i++) {
            curUV -= deltaUV * (0.75 + 0.5 * noise);
            float2 sUV = clamp(curUV, float2(0.002), float2(0.998));
            half3 sc = colorTex.sample(s, sUV).rgb;
            half sl = getLuma(sc);
            half skyMask = smoothstep(0.55h, 0.92h, sl);
            rayAcc += sc * skyMask * half(decay);
            decay *= 0.91;
        }
        float sunDistFade = 1.0 - smoothstep(0.25, 1.35, length((uv - sunPos) * float2(aspect, 1.0)));
        half3 sunTint = half3(1.10h, 0.98h, 0.82h);
        col += (rayAcc / 7.5h) * sunTint * half(u.godraysIntensity * u.sunVis * sunDistFade * 1.15);
    }

    // 11. PS2 Classic Atmosphere (Golden Haze & Dual-Radius Warm Diffusion)
    if (u.ps2Intensity > 0.01) {
        half p = half(saturate(u.ps2Intensity));
        float rPS2 = 6.5 * scale;
        half3 blurPS2 = 0.25h * (
            colorTex.sample(s, clamp(uv + float2( rPS2,  rPS2 * 0.7) * texel, float2(0.002), float2(0.998))).rgb +
            colorTex.sample(s, clamp(uv + float2(-rPS2, -rPS2 * 0.7) * texel, float2(0.002), float2(0.998))).rgb +
            colorTex.sample(s, clamp(uv + float2( rPS2 * 0.7, -rPS2) * texel, float2(0.002), float2(0.998))).rgb +
            colorTex.sample(s, clamp(uv + float2(-rPS2 * 0.7,  rPS2) * texel, float2(0.002), float2(0.998))).rgb
        );
        half3 goldenTint = half3(1.14h, 0.99h, 0.78h);
        half3 ps2Col = mix(col, max(col, blurPS2 * 1.08h), 0.45h * p) * mix(half3(1.0h), goldenTint, 0.72h * p);
        col = mix(col, saturate(ps2Col), p);
    }

    // 12. Levels (Black & White Point)
    half blk = half(clamp(u.levelsBlack, 0.0, 0.35));
    half wht = half(clamp(u.levelsWhite, 0.65, 1.0));
    if (blk > 0.001h || wht < 0.999h) {
        col = saturate((col - blk) / max(wht - blk, 0.05h));
    }

    // 13. Filmic ACES Tonemap
    if (u.tonemap > 0.01) {
        col = mix(col, acesFilm(col * 1.05h), half(saturate(u.tonemap)));
    }

    // 14. ColorMod GTA SA
    if (u.colormodIntensity > 0.005 || abs(u.colormodVibrance) > 0.005 || abs(u.colormodTemp) > 0.005) {
        col = applyColorMod(col, u.colormodIntensity, u.colormodVibrance, u.colormodTemp);
    }

    // 15. Color Grading
    if (u.gradingIntensity > 0.01) {
        half g = half(u.gradingIntensity);
        half3 graded = (col - 0.5h) * (1.0h + 0.18h * g) + 0.5h;
        half l = getLuma(col);
        half3 tint = mix(half3(0.96h, 1.0h, 1.05h), half3(1.04h, 1.0h, 0.95h), smoothstep(0.25h, 0.75h, l));
        graded *= mix(half3(1.0h), tint, saturate(0.5h * g));
        col = mix(col, saturate(graded), saturate(g * 0.8h));
    }

    // 16. Saturation, Vignette & Animated Film Grain
    col = mix(half3(getLuma(col)), col, half(u.saturation));

    if (u.vignette > 0.01) {
        half d = half(length((uv - 0.5) * 1.4142));
        half v = smoothstep(0.35h, 1.0h, d);
        col *= 1.0h - half(u.vignette) * v * v * 0.7h;
    }

    if (u.grainIntensity > 0.005) {
        float gNoise = ignNoise(in.position.xy + fract(u.timeSec * 60.0) * 173.0) - 0.5;
        half midMask = 1.0h - smoothstep(0.65h, 1.0h, getLuma(col)) * 0.65h;
        col += half(gNoise * u.grainIntensity * 0.12) * midMask;
    } else {
        col += half((noise - 0.5) / 255.0);
    }

    return half4(saturate(col), base.a);
}
)METAL";

// ============================================================================
// Pipeline & Resource Setup
// ============================================================================
static bool SetupMetalPipelines(id<MTLDevice> device, MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    if (!device || format == MTLPixelFormatInvalid || w < 4 || h < 4) return false;

    if (!g_aoPipeline || !g_compPipeline || g_mtlFormat != format) {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalShaderCStr];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            snprintf(g_statusStr, sizeof(g_statusStr), "Shader gagal compile");
            if (err) NSLog(@"[ARshade] Shader error: %@", err);
            return false;
        }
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
    }

    Class tdCls = objc_getClass("MTLTextureDescriptor");
    if (!tdCls) return false;

    if (!g_mtlCopyTex || !g_mtlPrevTex || !g_mtlAOTex || g_mtlW != w || g_mtlH != h || g_mtlCopyTex.pixelFormat != format) {
        MTLTextureDescriptor *td = [tdCls texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        g_mtlCopyTex = [device newTextureWithDescriptor:td];
        g_mtlPrevTex = [device newTextureWithDescriptor:td];
        g_hasPrevFrame = false;

        MTLTextureDescriptor *aoTd = [tdCls texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w/2 height:h/2 mipmapped:NO];
        aoTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        aoTd.storageMode = MTLStorageModePrivate;
        g_mtlAOTex = [device newTextureWithDescriptor:aoTd];

        g_mtlW = w;
        g_mtlH = h;
    }

    return (g_aoPipeline && g_compPipeline && g_mtlCopyTex && g_mtlPrevTex && g_mtlAOTex);
}

static void ProcessMetalDrawable(id<MTLCommandBuffer> cmdBuf, id<MTLDrawable> drawable) {
    if (!g_shaderEnabled || !cmdBuf || !drawable) return;
    if (![(id)drawable respondsToSelector:@selector(texture)]) return;

    id<MTLTexture> targetTex = [(id<CAMetalDrawable>)drawable texture];
    if (!targetTex) return;

    NSUInteger w = targetTex.width;
    NSUInteger h = targetTex.height;
    g_lastW = (int)w;
    g_lastH = (int)h;

    if (!SetupMetalPipelines(cmdBuf.device, targetTex.pixelFormat, w, h)) return;

    Class rpdCls = objc_getClass("MTLRenderPassDescriptor");
    if (!rpdCls) return;

    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double nowSec = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    if (g_startTime <= 0.0) g_startTime = nowSec;
    g_timeSec = (float)(nowSec - g_startTime);

    bool runAOPass = (g_aoIntensity > 0.01f);
    bool runMBlur  = (g_motionBlur > 0.01f);

    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlCopyTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    if (runMBlur && !g_hasPrevFrame) {
        [blit copyFromTexture:targetTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1) toTexture:g_mtlPrevTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        g_hasPrevFrame = true;
    } else if (!runMBlur) {
        g_hasPrevFrame = false;
    }
    [blit endEncoding];

    ShaderUniforms u = {
        g_aoIntensity, g_aoRadius, g_bloomIntensity, g_anamorphicIntensity,
        g_godraysIntensity, g_sunX, g_sunY, g_sunVis,
        g_wetIntensity, g_tiltShiftIntensity, g_caIntensity, g_grainIntensity,
        g_timeSec, g_levelsBlack, g_levelsWhite, g_ps2Intensity,
        g_gradingIntensity, (float)w, (float)h, g_saturation,
        g_vignette, g_sharpness, g_tonemap, g_motionBlur,
        g_velX, g_velY, g_speedFactor, g_fxaaStrength,
        g_colormodIntensity, g_colormodVibrance, g_colormodTemp, g_camPosX,
        g_camPosY, g_camPosZ, g_camFwdX, g_camFwdY,
        g_camFwdZ, g_camUpX, g_camUpY, g_camUpZ
    };

    if (runAOPass) {
        MTLRenderPassDescriptor *aoRPD = [rpdCls renderPassDescriptor];
        aoRPD.colorAttachments[0].texture = g_mtlAOTex;
        aoRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        aoRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> aoEnc = [cmdBuf renderCommandEncoderWithDescriptor:aoRPD];
        if (!aoEnc) return;
        [aoEnc setRenderPipelineState:g_aoPipeline];
        [aoEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
        [aoEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [aoEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [aoEnc endEncoding];
    }

    MTLRenderPassDescriptor *compRPD = [rpdCls renderPassDescriptor];
    compRPD.colorAttachments[0].texture = targetTex;
    compRPD.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    compRPD.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> compEnc = [cmdBuf renderCommandEncoderWithDescriptor:compRPD];
    if (!compEnc) return;
    [compEnc setRenderPipelineState:g_compPipeline];
    [compEnc setFragmentTexture:g_mtlCopyTex atIndex:0];
    [compEnc setFragmentTexture:g_mtlAOTex atIndex:1];
    [compEnc setFragmentTexture:g_mtlPrevTex atIndex:2];
    [compEnc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [compEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [compEnc endEncoding];

    if (runMBlur) {
        id<MTLTexture> tmp = g_mtlPrevTex;
        g_mtlPrevTex = g_mtlCopyTex;
        g_mtlCopyTex = tmp;
    }

    g_drawnFrames++;
    snprintf(g_statusStr, sizeof(g_statusStr), runAOPass ? "Optimal (2-Pass)" : "Ringan (1-Pass)");
}

// ============================================================================
// C Exports & Metal Present Hooks
// ============================================================================
extern "C" {
    __attribute__((visibility("default"))) void SetSSAOEnabled(bool enabled) {
        g_shaderEnabled = enabled;
        if (!enabled) g_hasPrevFrame = false;
    }
    __attribute__((visibility("default"))) void SetSSAOIntensity(float val)       { g_aoIntensity = val; }
    __attribute__((visibility("default"))) void SetSSAORadius(float val)          { g_aoRadius = val; }
    __attribute__((visibility("default"))) void SetBloomIntensity(float val)      { g_bloomIntensity = val; }
    __attribute__((visibility("default"))) void SetAnamorphicIntensity(float val) { g_anamorphicIntensity = val; }
    __attribute__((visibility("default"))) void SetGodRaysIntensity(float val)    { g_godraysIntensity = val; }
    __attribute__((visibility("default"))) void SetSunScreenPos(float x, float y, float vis) {
        g_sunX = x; g_sunY = y; g_sunVis = vis;
    }
    __attribute__((visibility("default"))) void SetWetIntensity(float val)        { g_wetIntensity = val; }
    __attribute__((visibility("default"))) void SetTiltShiftIntensity(float val)  { g_tiltShiftIntensity = val; }
    __attribute__((visibility("default"))) void SetCAIntensity(float val)         { g_caIntensity = val; }
    __attribute__((visibility("default"))) void SetGrainIntensity(float val)      { g_grainIntensity = val; }
    __attribute__((visibility("default"))) void SetLevelsBlack(float val)         { g_levelsBlack = val; }
    __attribute__((visibility("default"))) void SetLevelsWhite(float val)         { g_levelsWhite = val; }
    __attribute__((visibility("default"))) void SetPS2Intensity(float val)        { g_ps2Intensity = val; }
    __attribute__((visibility("default"))) void SetGradingIntensity(float val)    { g_gradingIntensity = val; }
    __attribute__((visibility("default"))) void SetSaturation(float val)          { g_saturation = val; }
    __attribute__((visibility("default"))) void SetVignette(float val)            { g_vignette = val; }
    __attribute__((visibility("default"))) void SetSharpness(float val)           { g_sharpness = val; }
    __attribute__((visibility("default"))) void SetTonemap(float val)             { g_tonemap = val; }
    __attribute__((visibility("default"))) void SetMotionBlur(float val)          { g_motionBlur = val; }
    __attribute__((visibility("default"))) void SetFXAAStrength(float val)        { g_fxaaStrength = val; }
    __attribute__((visibility("default"))) void SetColorModIntensity(float val)   { g_colormodIntensity = val; }
    __attribute__((visibility("default"))) void SetColorModVibrance(float val)    { g_colormodVibrance = val; }
    __attribute__((visibility("default"))) void SetColorModTemp(float val)        { g_colormodTemp = val; }
    __attribute__((visibility("default"))) void SetMotionVelocity(float vx, float vy, float speed) {
        g_velX = vx;
        g_velY = vy;
        g_speedFactor = speed;
    }
    __attribute__((visibility("default"))) void SetCamera3DState(float px, float py, float pz,
                                                                 float fx, float fy, float fz,
                                                                 float ux, float uy, float uz) {
        g_camPosX = px; g_camPosY = py; g_camPosZ = pz;
        g_camFwdX = fx; g_camFwdY = fy; g_camFwdZ = fz;
        g_camUpX  = ux; g_camUpY  = uy; g_camUpZ  = uz;
    }
    __attribute__((visibility("default"))) const char* GetSSAODebugInfo() {
        snprintf(g_debugBuffer, sizeof(g_debugBuffer), "Draw:%d | %dx%d | %s",
                 g_drawnFrames, g_lastW, g_lastH, g_statusStr);
        return g_debugBuffer;
    }
}

static IMP orig_presentDrawable = NULL;
static IMP orig_presentDrawableAtTime = NULL;
static IMP orig_presentDrawableAfterMin = NULL;

static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawable) ((void (*)(id, SEL, id<MTLDrawable>))orig_presentDrawable)(self, _cmd, drawable);
}
static void hooked_presentDrawableAtTime(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval time) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAtTime) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAtTime)(self, _cmd, drawable, time);
}
static void hooked_presentDrawableAfterMin(id self, SEL _cmd, id<MTLDrawable> drawable, CFTimeInterval dur) {
    ProcessMetalDrawable((id<MTLCommandBuffer>)self, drawable);
    if (orig_presentDrawableAfterMin) ((void (*)(id, SEL, id<MTLDrawable>, CFTimeInterval))orig_presentDrawableAfterMin)(self, _cmd, drawable, dur);
}

__attribute__((constructor))
static void InitGraphicsHooks() {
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
                Method m1 = class_getInstanceMethod(cbCls, @selector(presentDrawable:));
                if (m1) { orig_presentDrawable = method_getImplementation(m1); method_setImplementation(m1, (IMP)hooked_presentDrawable); }
                Method m2 = class_getInstanceMethod(cbCls, @selector(presentDrawable:atTime:));
                if (m2) { orig_presentDrawableAtTime = method_getImplementation(m2); method_setImplementation(m2, (IMP)hooked_presentDrawableAtTime); }
                Method m3 = class_getInstanceMethod(cbCls, @selector(presentDrawable:afterMinimumDuration:));
                if (m3) { orig_presentDrawableAfterMin = method_getImplementation(m3); method_setImplementation(m3, (IMP)hooked_presentDrawableAfterMin); }
            }
        }
    }
}
