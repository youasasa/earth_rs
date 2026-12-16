//! **屏幕文字 HUD**：在窗口左上角画几行信息（IMU 数据）。
//!
//! # 为什么自己做
//!
//! 引擎（`render-scene`）是 3D 场景图 + 透视相机，没有「屏幕空间的 2D
//! 文字」概念——而这个示例要实时把串口数据**画到窗口里**（用户要求）。
//!
//! 所以这里用最小的一招：
//!
//! 1. 一张 `Rgba8UnormSrgb` 纹理（CPU 端用 5×7 点阵字体画字，每 250ms
//!    重填一次 → `queue.write_texture`）
//! 2. 一个**全屏三角形**的渲染管线（不依赖相机 / 场景图），在
//!    `renderer.draw(...)` 之后叠画到同一个颜色目标上（LoadOp::Load）
//! 3. 片元着色器用 `textureLoad` 按像素坐标查 HUD 纹理（显式坐标，
//!    不走采样器，避免 UV 翻转与过滤糊字）
//!
//! 文字是 ASCII 的（`acc` / `gyro` / `q` / 数字），5×7 点阵够用。

/// HUD 纹理尺寸（像素）：宽 720、高 96 → 每行 6px 宽（5 字宽 + 1 间距）、
/// 8px 高，能放 12 行。
pub const TEXTURE_W: u32 = 1920;
pub const TEXTURE_H: u32 = 1080;

/// 5×7 点阵字体：每字符 5 列 × 7 行（每列一个 u8，低位 = 上面一行）。
///
/// 覆盖这个示例要用的字符：数字、几个大写字母、符号。没收录的字符画空格。
fn glyph(c: char) -> [u8; 5] {
    match c {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00],
        '0' => [0x3E, 0x51, 0x49, 0x45, 0x3E],
        '1' => [0x00, 0x42, 0x7F, 0x40, 0x00],
        '2' => [0x42, 0x61, 0x51, 0x49, 0x46],
        '3' => [0x21, 0x41, 0x45, 0x4B, 0x31],
        '4' => [0x18, 0x14, 0x12, 0x7F, 0x10],
        '5' => [0x27, 0x45, 0x45, 0x45, 0x39],
        '6' => [0x3C, 0x4A, 0x49, 0x49, 0x30],
        '7' => [0x01, 0x71, 0x09, 0x05, 0x03],
        '8' => [0x36, 0x49, 0x49, 0x49, 0x36],
        '9' => [0x06, 0x49, 0x49, 0x29, 0x1E],
        '.' => [0x00, 0x60, 0x60, 0x00, 0x00],
        '-' => [0x08, 0x08, 0x08, 0x08, 0x08],
        '+' => [0x08, 0x08, 0x3E, 0x08, 0x08],
        ',' => [0x00, 0x50, 0x30, 0x00, 0x00],
        ':' => [0x00, 0x36, 0x36, 0x00, 0x00],
        '(' => [0x00, 0x1C, 0x22, 0x41, 0x00],
        ')' => [0x00, 0x41, 0x22, 0x1C, 0x00],
        '|' => [0x00, 0x00, 0x7F, 0x00, 0x00],
        '=' => [0x14, 0x14, 0x14, 0x14, 0x14],
        '_' => [0x40, 0x40, 0x40, 0x40, 0x40],
        '/' => [0x20, 0x10, 0x08, 0x04, 0x02],
        'A' => [0x7E, 0x11, 0x11, 0x11, 0x7E],
        'C' => [0x3E, 0x41, 0x41, 0x41, 0x22],
        'G' => [0x3E, 0x41, 0x49, 0x49, 0x7A],
        'I' => [0x00, 0x41, 0x7F, 0x41, 0x00],
        'M' => [0x7F, 0x02, 0x0C, 0x02, 0x7F],
        'O' => [0x3E, 0x41, 0x41, 0x41, 0x3E],
        'Q' => [0x3E, 0x41, 0x51, 0x21, 0x5E],
        'X' => [0x63, 0x14, 0x08, 0x14, 0x63],
        'Y' => [0x03, 0x04, 0x78, 0x04, 0x03],
        'Z' => [0x61, 0x51, 0x49, 0x45, 0x43],
        'a' => [0x20, 0x54, 0x54, 0x54, 0x78],
        'c' => [0x38, 0x44, 0x44, 0x44, 0x28],
        'e' => [0x38, 0x54, 0x54, 0x54, 0x18],
        'g' => [0x18, 0xA4, 0xA4, 0xA4, 0x7C],
        'o' => [0x38, 0x44, 0x44, 0x44, 0x38],
        'q' => [0x7C, 0x24, 0x24, 0x24, 0x18],
        'r' => [0x7C, 0x08, 0x04, 0x04, 0x08],
        's' => [0x48, 0x54, 0x54, 0x54, 0x20],
        't' => [0x04, 0x3F, 0x44, 0x40, 0x20],
        'x' => [0x44, 0x28, 0x10, 0x28, 0x44],
        'y' => [0x0C, 0x50, 0x50, 0x50, 0x3C],
        'z' => [0x44, 0x64, 0x54, 0x4C, 0x44],
        'b' => [0x7F, 0x20, 0x40, 0x40, 0x3C],
        'd' => [0x38, 0x44, 0x44, 0x48, 0x7F],
        'f' => [0x04, 0x3E, 0x04, 0x04, 0x00],
        'h' => [0x7F, 0x08, 0x04, 0x04, 0x78],
        'i' => [0x00, 0x44, 0x7D, 0x40, 0x00],
        'j' => [0x20, 0x40, 0x3D, 0x00, 0x00],
        'k' => [0x7F, 0x10, 0x28, 0x44, 0x00],
        'l' => [0x00, 0x41, 0x7F, 0x40, 0x00],
        'm' => [0x7C, 0x04, 0x78, 0x04, 0x78],
        'n' => [0x7C, 0x08, 0x04, 0x04, 0x78],
        'p' => [0xFC, 0x24, 0x24, 0x24, 0x18],
        'u' => [0x3C, 0x40, 0x40, 0x20, 0x7C],
        'v' => [0x1C, 0x20, 0x40, 0x20, 0x1C],
        'w' => [0x3C, 0x40, 0x30, 0x40, 0x3C],
        'R' => [0x7F, 0x09, 0x19, 0x29, 0x46],
        'P' => [0x7F, 0x09, 0x09, 0x09, 0x06],
        'B' => [0x7F, 0x49, 0x49, 0x49, 0x36],
        'F' => [0x7F, 0x09, 0x09, 0x09, 0x01],
        'T' => [0x01, 0x01, 0x7F, 0x01, 0x01],
        'L' => [0x7F, 0x40, 0x40, 0x40, 0x40],
        'N' => [0x7F, 0x02, 0x04, 0x08, 0x7F],
        'S' => [0x46, 0x49, 0x49, 0x49, 0x31],
        'U' => [0x3F, 0x40, 0x40, 0x40, 0x3F],
        'V' => [0x1F, 0x20, 0x40, 0x20, 0x1F],
        'W' => [0x3F, 0x40, 0x38, 0x40, 0x3F],
        'D' => [0x7F, 0x41, 0x41, 0x41, 0x3E],
        'E' => [0x7F, 0x49, 0x49, 0x49, 0x41],
        'H' => [0x7F, 0x08, 0x08, 0x08, 0x7F],
        'K' => [0x7F, 0x08, 0x14, 0x22, 0x41],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

/// 把一段文字画到 RGBA 缓冲（`w × h`）上，左上角 `(x0, y0)` 起。
///
/// 字符 6×8 像素（5 宽 + 1 间距、7 高 + 1 间距），颜色 `color`。
/// 超出边界的部分丢弃。
/// 带缩放倍率的绘制：`scale = 2` → 字是 12×16 像素（比 1 倍清楚）。
pub fn draw_text_scaled(
    buf: &mut [u8],
    (w, h): (u32, u32),
    (x0, y0): (u32, u32),
    text: &str,
    color: [u8; 4],
    scale: u32,
) {
    let scale = scale.max(1);
    let mut x = x0;
    for c in text.chars() {
        let g = glyph(c);
        for (col, bits) in g.iter().enumerate() {
            for row in 0..7u32 {
                if (bits >> row) & 1 == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let px = x + col as u32 * scale + dx;
                            let py = y0 + row * scale + dy;
                            if px < w && py < h {
                                let i = ((py * w + px) * 4) as usize;
                                buf[i..i + 4].copy_from_slice(&color);
                            }
                        }
                    }
                }
            }
        }
        x += 6 * scale;
    }
}

/// 清空 HUD 缓冲（透明黑）。
pub fn clear(buf: &mut [u8]) {
    buf.fill(0);
    for px in buf.as_chunks_mut::<4>().0 {
        px[3] = 0; // 全透明
    }
}

// ---------------------------------------------------------------------------
// GPU 侧：HUD 纹理 + 全屏三角形管线
// ---------------------------------------------------------------------------

/// HUD 的 WGSL：顶点用 3 个顶点拼全屏三角形，片元按**像素坐标**直接
/// 查 HUD 纹理（`textureLoad`，不走采样器/UV，避免过滤糊字与翻转）。
const HUD_WGSL: &str = r#"
struct Hud {
    // 视口宽度 / 高度（像素）
    size: vec2<f32>,
    // HUD 纹理尺寸（像素）
    tex: vec2<f32>,
};

@group(0) @binding(0) var<uniform> hud: Hud;
@group(0) @binding(1) var hud_tex: texture_2d<f32>;

// 全屏三角形：3 个顶点，覆盖整个视口（顶点坐标直接是 NDC）。
struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // 大三角形：(−1,−1) (3,−1) (−1,3)
    var p = vec2<f32>(-1.0, -1.0);
    if vi == 1u { p = vec2<f32>(3.0, -1.0); }
    if vi == 2u { p = vec2<f32>(-1.0, 3.0); }
    return VsOut(vec4<f32>(p, 0.0, 1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // 像素坐标：NDC → [0, size]（左下原点 → 转成左上原点给纹理）。
    let px = in.pos.xy;
    // 只在左上角 tex 区域画文字（其余透明）。
    // HUD 纹理按「行 0 = 屏幕顶部」存：用 py 从顶部算。
    let top = px.y; // 屏幕坐标 y 向下（builtin position 的 y 已向下）
    // 纹理坐标：我们存的像素（行 0 在屏幕顶上）→ 直接用 (px.x, top)。
    let uv = vec2<i32>(i32(px.x), i32(top));
    if (uv.x < 0 || uv.y < 0 || f32(uv.x) >= hud.tex.x || f32(uv.y) >= hud.tex.y) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let c = textureLoad(hud_tex, uv, 0);
    // 预乘到「直接叠加」（纹理的 rgb 已经是白色字 / 已按 alpha 乘）。
    return vec4<f32>(c.rgb, c.a);
}
"#;

/// HUD 渲染器：纹理 + 管线 + 每帧更新。
pub struct HudRenderer {
    /// HUD 纹理（每 250ms 重填像素）。
    texture: wgpu::Texture,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    /// CPU 端像素缓冲（`TEXTURE_W × TEXTURE_H × 4`）。
    buf: Vec<u8>,
    /// 上次写入纹理时的内容（避免每帧重复写）。
    dirty: bool,
}

impl HudRenderer {
    /// 建纹理 + 管线（颜色格式 = surface 格式；sample_count = 1）。
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hud texture"),
            size: wgpu::Extent3d {
                width: TEXTURE_W,
                height: TEXTURE_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hud shader"),
            source: wgpu::ShaderSource::Wgsl(HUD_WGSL.into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hud uniform"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &uniform,
            0,
            bytemuck::cast_slice(&[
                TEXTURE_W as f32,
                TEXTURE_H as f32,
                TEXTURE_W as f32,
                TEXTURE_H as f32,
            ]),
        );
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hud bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hud bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hud layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hud pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    // **alpha 混合**（叠加）：透明处不盖住 3D 画面。
                    // 之前用 None（= REPLACE）→ 整屏被透明像素替换成全白。
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            texture,
            pipeline,
            bind_group,
            buf: vec![0u8; (TEXTURE_W * TEXTURE_H * 4) as usize],
            dirty: true,
        }
    }

    /// 清空 + 画几行文字（左上角）+ 三个轴标签 `X`/`Y`/`Z`（屏幕坐标）。
    ///
    /// `labels`：每个 `(字符, 屏幕像素坐标, 颜色)`——由调用方把 3D 轴端点
    /// 投影到屏幕得到。`screen` 是当前窗口像素尺寸（HUD 纹理比窗口大，
    /// 直接按像素写）。
    pub fn set_text_and_labels(
        &mut self,
        lines: &[String],
        labels: &[(char, (f32, f32), [u8; 4])],
    ) {
        clear(&mut self.buf);
        for (ch, (sx, sy), color) in labels {
            // 标签文字：在端点画一个字母（2 倍大小，带一点点偏移居中）。
            let x = sx.max(0.0) as u32;
            let y = sy.max(0.0) as u32;
            let s = [*ch].iter().collect::<String>();
            draw_text_scaled(&mut self.buf, (TEXTURE_W, TEXTURE_H), (x, y), &s, *color, 2);
        }
        // 左边留 6px 边距，顶部留 4px；**2 倍缩放**（12×16 字，清楚）。
        let mut y = 4u32;
        for line in lines {
            draw_text_scaled(
                &mut self.buf,
                (TEXTURE_W, TEXTURE_H),
                (6, y),
                line,
                [255, 255, 255, 255],
                2,
            );
            y += 18;
            if y >= TEXTURE_H {
                break;
            }
        }
        self.dirty = true;
    }

    /// 有改动就把 CPU 缓冲写进 GPU 纹理（每行按 256 字节对齐的写法：
    /// `write_texture` 支持任意 `bytes_per_row`，无需对齐）。
    pub fn prepare(&mut self, queue: &wgpu::Queue) {
        if !self.dirty {
            return;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.buf,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TEXTURE_W * 4),
                rows_per_image: Some(TEXTURE_H),
            },
            wgpu::Extent3d {
                width: TEXTURE_W,
                height: TEXTURE_H,
                depth_or_array_layers: 1,
            },
        );
        self.dirty = false;
    }

    /// 在 `encoder` 里加一个 HUD pass（**LoadOp::Load**，不清屏，纯叠加）。
    ///
    /// 必须在 `renderer.draw(...)` 之后调用（或者至少在其后录制）：
    /// 要用同一个 `encoder`，且 `target` 已有内容。
    pub fn draw(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hud pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 点阵字符不是全 0：画上去的像素会变（「0」在 5×7 里有点）。
    #[test]
    fn 数字有点阵() {
        assert!(glyph('0').iter().any(|&b| b != 0));
        assert!(glyph('1').iter().any(|&b| b != 0));
        assert!(glyph('a').iter().any(|&b| b != 0));
        // 空格是全 0
        assert!(glyph(' ').iter().all(|&b| b == 0));
    }

    /// draw_text 真的写了像素（画 "0" 后缓冲里有非零）。
    #[test]
    fn 画文字会写入像素() {
        let (w, h) = (64u32, 16u32);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        draw_text_scaled(&mut buf, (w, h), (0, 0), "0", [255, 255, 255, 255], 1);
        assert!(buf.iter().any(|&b| b != 0), "画 '0' 后应有像素");
        // 超出范围的坐标不 panic
        draw_text_scaled(&mut buf, (w, h), (100, 100), "0", [255, 255, 255, 255], 1);
    }
}
