#[test]
fn t() {
    let a: [f32;16] = [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,0.002,1.0, 0.,0.,0.1,0.];
    let m = glam::Mat4::from_cols_array(&a);
    let v = m * glam::Vec4::new(0.,0.,-0.1,1.);
    println!("result={:?} ndc={}", v, v.z/v.w);
    println!("col2={:?}", m.col(2));
    println!("col3={:?}", m.col(3));
}
