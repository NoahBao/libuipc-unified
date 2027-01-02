includes("hello_affine_body")
includes("hello_simplicial_complex")
if has_config("backend_cuda") then
    includes("wrecking_ball")
    includes("jenga")
    includes("newtons_cradle")
    includes("newtons_cradle_soft")
end
