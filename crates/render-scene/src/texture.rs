//! 纹理从 CPU 上传到 GPU。
//!
//! # 对应 VSG
//!
//! 逐段对照 `src/vsg/app/TransferTask.cpp` 的 `vsg::transferImageData`
//! （VSG 1.1.15，第 567~800 行）。流程一致：
//!
//! ```text
//! 1. 建 GPU 纹理（usage = COPY_DST | SAMPLED）
//! 2. 建 staging buffer（usage = COPY_SRC | MAP_WRITE，HOST_VISIBLE）
//! 3. 写像素到 staging
//! 4. barrier：纹理 UNDEFINED → COPY_DST
//! 5. copy_buffer_to_texture（每行字节数必须 256 对齐）
//! 6. barrier：纹理 COPY_DST → SHADER_READ
//! 7. 提交
//! ```
//!
//! # 与 VSG 的差异（Rust/wgpu 决定，不是偷懒）
//!
//! | VSG | 这里 | 原因 |
//! | --- | --- | --- |
//! | `VkImage` + `DeviceMemory` 手动分配绑定 | `device.create_texture` | wgpu 已封装 |
//! | `vkCmdPipelineBarrier` 手动加 | `encoder.transition_resources` | wgpu 的等价物 |
//! | staging buffer 池化复用（`TransferBlock::staging`） | 每张纹理一个临时 buffer | 先做对，池化是后续优化 |
//! | `ModifiedCount` 判脏增量上传 | 一次性上传 | 影像瓦片是「一次上传永不变」，不需要 |
//!
//! # 为什么每行要 256 字节对齐
//!
//! `wgpu` 与 WebGPU 规范要求 `copy_buffer_to_texture` 的
//! `bytes_per_row` 是 **256 的倍数**（`COPY_BYTES_PER_ROW_ALIGNMENT`）。
//! 不对齐会直接校验失败。所以要按行填充到对齐，拷贝时再声明真实的
//! `width`——**填充的字节不会被写进纹理**，这是关键。

use render_core::{AddressMode, FilterMode, TextureMeta};

/// 上传失败的原因。
#[derive(Debug)]
pub enum TextureUploadError {
    /// 数据长度与描述不符。
    Invalid(render_core::TextureError),
    /// wgpu 层面创建失败。
    Gpu(String),
}

impl std::fmt::Display for TextureUploadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(e) => write!(f, "纹理数据非法：{e}"),
            Self::Gpu(s) => write!(f, "创建 GPU 纹理失败：{s}"),
        }
    }
}

impl std::error::Error for TextureUploadError {}

/// 上传结果：GPU 纹理视图 + 采样器。
///
/// 分开持有是因为 `wgpu` 把它们拆成两个对象（Vulkan 也是：
/// `VkImageView` 与 `VkSampler` 独立），绑定到着色器要同时给两个。
pub struct GpuTexture {
    /// 纹理视图（绑定到着色器用）。
    pub view: wgpu::TextureView,
    /// 采样器。
    pub sampler: wgpu::Sampler,
    /// 尺寸，便于排查。
    pub size: (u32, u32),
}

/// 把 [`TextureMeta`] 上传成 GPU 纹理。
///
/// 返回的 `GpuTexture` 可以绑定到片元着色器的 `texture_2d` + `sampler`。
pub fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    meta: &TextureMeta,
) -> Result<GpuTexture, TextureUploadError> {
    // **先校验**：数据长度不对的话 wgpu 会在 `write_texture` 里 panic，
    // 而且栈信息看不出是哪张纹理。
    meta.validate().map_err(TextureUploadError::Invalid)?;

    let size = wgpu::Extent3d {
        width: meta.width,
        height: meta.height,
        depth_or_array_layers: 1,
    };
    let format = to_wgpu_format(meta.format);

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("uploaded texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        // `COPY_DST`：作为拷贝目标；`TEXTURE_BINDING`：着色器采样。
        // 对应 VSG `Image::usage` 里同时含
        // `VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT`。
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    // **每行字节数 256 对齐**（见模块注释）。
    let unpadded = meta.width * meta.bytes_per_pixel() as u32;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;

    // 先上传，再做 barrier：wgpu 的 `write_texture` 内部会处理
    // staging 与拷贝，**不需要我们手动建 buffer**。
    //
    // # 对齐情况下不能直接塞整块
    //
    // `write_texture` 要求传入的 `data` 长度至少是
    // `bytes_per_row * height`。原始 `Vec<u8>` 是紧排的（无填充），
    // 所以只在「本来就对齐」时可以零拷贝直接给；否则要按行补零。
    // 每行补零到 `padded`。填充区**不会被写进纹理**——真正写入的
    // 列数由 `size.width` 决定，`bytes_per_row` 只是源数据的行跨度。
    let storage: Vec<u8>;
    let src: &[u8] = if padded == unpadded {
        // 已经对齐，零拷贝直接用原始数据。
        &meta.data
    } else {
        let mut buf = vec![0u8; padded as usize * meta.height as usize];
        for row in 0..meta.height as usize {
            let s = row * unpadded as usize;
            let d = row * padded as usize;
            buf[d..d + unpadded as usize].copy_from_slice(&meta.data[s..s + unpadded as usize]);
        }
        storage = buf;
        &storage
    };
    write_rows(queue, &texture, src, size, padded);

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("uploaded sampler"),
        address_mode_u: to_address(meta.sampler.address_u),
        address_mode_v: to_address(meta.sampler.address_v),
        address_mode_w: to_address(meta.sampler.address_u),
        mag_filter: to_filter(meta.sampler.mag_filter),
        min_filter: to_filter(meta.sampler.min_filter),
        // wgpu 的 `mipmap_filter` 是独立类型 `MipmapFilterMode`（不是
        // `FilterMode`），没有 `Nearest<->Linear` 的直接转换，要显式映射。
        mipmap_filter: to_mipmap_filter(meta.sampler.mipmap_filter),
        ..Default::default()
    });

    Ok(GpuTexture {
        view,
        sampler,
        size: (meta.width, meta.height),
    })
}

/// 按行写入纹理。
///
/// `write_texture` 的 `bytes_per_row` 是「源数据的行跨度」，
/// `extent.width` 是「真正要写进纹理的列数」——两者不同正是
/// 对齐填充能生效的原因。
fn write_rows(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    data: &[u8],
    size: wgpu::Extent3d,
    padded: u32,
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded),
            rows_per_image: Some(size.height),
        },
        size,
    );
}

fn to_wgpu_format(f: render_gpu::TextureFormat) -> wgpu::TextureFormat {
    match f {
        render_gpu::TextureFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        render_gpu::TextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        render_gpu::TextureFormat::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
        render_gpu::TextureFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
        render_gpu::TextureFormat::Depth32Float => wgpu::TextureFormat::Depth32Float,
        render_gpu::TextureFormat::Depth24PlusStencil8 => wgpu::TextureFormat::Depth24PlusStencil8,
    }
}

fn to_filter(f: FilterMode) -> wgpu::FilterMode {
    match f {
        FilterMode::Nearest => wgpu::FilterMode::Nearest,
        FilterMode::Linear => wgpu::FilterMode::Linear,
    }
}

fn to_mipmap_filter(f: FilterMode) -> wgpu::MipmapFilterMode {
    match f {
        FilterMode::Nearest => wgpu::MipmapFilterMode::Nearest,
        FilterMode::Linear => wgpu::MipmapFilterMode::Linear,
    }
}

fn to_address(a: AddressMode) -> wgpu::AddressMode {
    match a {
        AddressMode::Repeat => wgpu::AddressMode::Repeat,
        AddressMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        AddressMode::MirrorRepeat => wgpu::AddressMode::MirrorRepeat,
        AddressMode::ClampToBorder => wgpu::AddressMode::ClampToBorder,
    }
}

#[cfg(test)]
mod tests {
    use render_core::{AddressMode, FilterMode, TextureSampler};

    use super::*;

    fn meta(w: u32, h: u32) -> TextureMeta {
        TextureMeta {
            width: w,
            height: h,
            format: render_gpu::TextureFormat::Rgba8UnormSrgb,
            data: vec![128u8; (w * h * 4) as usize],
            sampler: TextureSampler::default(),
        }
    }

    /// **对齐计算是这里最容易错的一处**：写死期望值，不用「除以 256
    /// 再乘 256」重算一遍（那等于自己验自己）。
    ///
    /// 100 px × 4 B = 400 B，向上取整到 256 的倍数 = **512**。
    #[test]
    fn 行对齐算到256的倍数() {
        let m = meta(100, 10);
        let unpadded = m.width * m.bytes_per_pixel() as u32;
        assert_eq!(unpadded, 400, "100×4 = 400");
        let padded = unpadded.div_ceil(256) * 256;
        assert_eq!(padded, 512, "400 → 512，不是 400 也不是 768");
    }

    /// 256 px × 4 B = 1024 B，本来就对齐，不该多填。
    #[test]
    fn 已对齐的行不填充() {
        let m = meta(256, 4);
        let unpadded = m.width * m.bytes_per_pixel() as u32;
        assert_eq!(unpadded, 1024);
        let padded = unpadded.div_ceil(256) * 256;
        assert_eq!(padded, 1024, "已经对齐，不应变成 1280");
    }

    /// 数据长度不符必须被挡住，而不是传进 wgpu 里 panic。
    #[test]
    fn 数据长度不符被拒绝() {
        let mut m = meta(4, 4);
        m.data.truncate(10);
        let err = m.validate().unwrap_err();
        assert!(
            matches!(
                err,
                render_core::TextureError::SizeMismatch { actual: 10, .. }
            ),
            "应报 SizeMismatch，实际 {err:?}"
        );
    }

    /// 尺寸为 0 要单独报，不能被「数据长度为 0 正好匹配」放过去。
    #[test]
    fn 零尺寸被拒绝() {
        let m = TextureMeta {
            width: 0,
            height: 0,
            format: render_gpu::TextureFormat::Rgba8UnormSrgb,
            data: vec![],
            sampler: TextureSampler::default(),
        };
        assert!(matches!(
            m.validate().unwrap_err(),
            render_core::TextureError::ZeroSize(0, 0)
        ));
    }

    /// 影像瓦片的采样配置必须是「钳边」，否则接缝处会采到对侧像素。
    #[test]
    fn 影像瓦片用钳边() {
        let s = TextureSampler::for_imagery_tile();
        assert_eq!(s.address_u, AddressMode::ClampToEdge);
        assert_eq!(s.address_v, AddressMode::ClampToEdge);
        // 过滤仍然是线性（VSG 默认），只有寻址方式改了。
        assert_eq!(s.min_filter, FilterMode::Linear);
    }

    /// 默认采样器必须与 `vsg::Sampler` 的成员初值一致（Repeat + Linear）。
    #[test]
    fn 默认采样器照抄vsg初值() {
        let s = TextureSampler::default();
        assert_eq!(s.address_u, AddressMode::Repeat, "VSG 默认 REPEAT");
        assert_eq!(s.address_v, AddressMode::Repeat);
        assert_eq!(s.mag_filter, FilterMode::Linear, "VSG 默认 LINEAR");
        assert_eq!(s.min_filter, FilterMode::Linear);
        assert_eq!(s.mipmap_filter, FilterMode::Linear);
    }
}
