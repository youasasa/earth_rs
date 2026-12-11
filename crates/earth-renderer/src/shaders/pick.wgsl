// GPU ID 拾取着色器。
//
// # 与 Cesium Scene.pick 的对应
//
// Cesium 的拾取 pass 把每个对象的 pick id 编码进颜色，再读回鼠标处
// 那一个像素。这里用 R32Uint 直接写 u32，省掉 RGBA8 的编解码，
// 也不必担心 sRGB / 颜色空间转换把 ID 改掉。
//
// # 变换链必须和 earth.wgsl 逐字一致
//
// 拾取 pass 与颜色 pass 画的是**同一批顶点缓冲**，只是相机 uniform
// 换成了缩到 1×1 的拾取视锥投影。若这里的 `R·A·p + R·(O−C)` 与
// 颜色 pass 有任何差异，点中的像素会指向另一个瓦片，且不会报错。

struct Camera {
    projection: mat4x4<f32>,
};

struct Object {
    linear: mat4x4<f32>,
    translation: vec4<f32>,
    base_color: vec4<f32>,
};

// WGSL uniform 地址空间要求 struct 对齐到 16 字节，显式补齐 4 个 u32。
// 每个瓦片占用一个 256 字节对齐的 slot，通过 dynamic offset 切换。
struct PickId {
    value: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> object: Object;
@group(2) @binding(0) var<uniform> pick_id: PickId;

struct VsIn {
    @location(0) position: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn) -> @builtin(position) vec4<f32> {
    let rotated = object.linear * vec4<f32>(in.position, 1.0);
    let eye_pos = rotated.xyz + object.translation.xyz;
    return camera.projection * vec4<f32>(eye_pos, 1.0);
}

@fragment
fn fs_main() -> @location(0) u32 {
    return pick_id.value;
}
