#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/affine_body_constitution.h>
#include <uipc/constitution/hookean_spring.h>
#include <uipc/constitution/stable_neo_hookean.h>
#include <algorithm>
#include <cmath>

namespace
{
using namespace uipc;
using namespace uipc::core;
using namespace uipc::geometry;
using namespace uipc::constitution;

constexpr Float Gravity  = 9.8;
constexpr Float CubeSize = 0.2;

// AL-IPC adds a contact when the gap would close and then restores a gap of
// d_hat within the step, so d_hat must be small against the motion per step.
Float d_hat(const std::string& pipeline)
{
    return pipeline == "ipc" ? 0.005 : 1e-4;
}

struct CubeCase
{
    std::string integrator  = "bdf1";
    std::string pipeline    = "ipc";
    bool        fem         = false;
    Float       dt          = 0.01;
    Float       gap         = 0.0;  // from the bottom face to the ground
    Float       vx          = 0.0;
    Float       friction_mu = 0.0;
    Float       restitution = 0.0;
    SizeT       frames      = 100;
    // dump here, finish, then recover and finish again (0: off)
    SizeT dump_frame = 0;
};

// The mean vertex position of a cube above the ground, per frame.
vector<Vector3> simulate_cube(const std::string& output_path, const CubeCase& c)
{
    Engine engine{"cuda", output_path};
    World  world{engine};

    auto config                             = test::Scene::default_config();
    config["dt"]                            = c.dt;
    config["gravity"]                       = Vector3{0, -Gravity, 0};
    config["contact"]["enable"]             = true;
    config["contact"]["d_hat"]              = d_hat(c.pipeline);
    config["newton"]["velocity_tol"]        = 1e-4;
    config["contact"]["friction"]["enable"] = c.friction_mu > 0.0;
    config["contact"]["constitution"]       = c.pipeline;
    config["integrator"]["type"]            = c.integrator;
    config["integrator"]["velocity_filter"]["restitution"] = c.restitution;
    test::Scene::dump_config(config, output_path);

    Scene scene{config};
    scene.contact_tabular().default_model(c.friction_mu, 1.0_GPa);

    Transform pre_transform = Transform::Identity();
    pre_transform.scale(CubeSize);
    SimplicialComplexIO io{pre_transform};
    auto cube = io.read(fmt::format("{}{}", AssetDir::tetmesh_path(), "cube.msh"));
    label_surface(cube);
    label_triangle_orient(cube);

    Float min_y = cube.positions().view()[0].y();
    for(auto& p : cube.positions().view())
        min_y = std::min(min_y, p.y());
    const Vector3 offset{0.0, c.gap - min_y, 0.0};

    if(c.fem)
    {
        StableNeoHookean{}.apply_to(cube, ElasticModuli::youngs_poisson(10.0_MPa, 0.4));
        for(auto& p : view(cube.positions()))
            p += offset;
        for(auto& v : view(*cube.vertices().find<Vector3>(builtin::velocity)))
            v = Vector3{c.vx, 0.0, 0.0};
    }
    else
    {
        AffineBodyConstitution{}.apply_to(cube, 100.0_MPa);
        view(cube.transforms())[0].block<3, 1>(0, 3) = offset;
        view(*cube.instances().find<Matrix4x4>(builtin::velocity))[0](0, 3) = c.vx;
    }

    auto object            = scene.objects().create("cube");
    auto [slot, rest_slot] = object->geometries().create(cube);
    object->geometries().create(ground(0.0));

    world.init(scene);
    REQUIRE(world.is_valid());

    auto center = [&]() -> Vector3
    {
        auto*           geo = slot->geometry().as<SimplicialComplex>();
        Vector3         sum = Vector3::Zero();
        const Matrix4x4 T   = geo->transforms().view()[0];
        for(auto& p : geo->positions().view())
            sum += T.block<3, 3>(0, 0) * p + T.block<3, 1>(0, 3);
        return sum / static_cast<Float>(geo->vertices().size());
    };

    vector<Vector3> centers{center()};
    auto            finish = [&]
    {
        while(world.frame() < c.frames)
        {
            world.advance();
            REQUIRE(world.is_valid());
            world.retrieve();
            centers.push_back(center());
            if(world.frame() == c.dump_frame)
                REQUIRE(world.dump());
        }
    };
    finish();
    if(c.dump_frame > 0)
    {
        REQUIRE(world.recover(c.dump_frame));
        finish();
    }
    return centers;
}

// The end position of a mass on a spring that is fixed at the other end.
Float simulate_spring(const std::string& output_path, const std::string& integrator, Float dt, SizeT frames)
{
    Engine engine{"cuda", output_path};
    World  world{engine};

    auto config                                 = test::Scene::default_config();
    config["dt"]                                = dt;
    config["gravity"]                           = Vector3{0, -Gravity, 0};
    config["contact"]["enable"]                 = false;
    config["integrator"]["type"]                = integrator;
    config["newton"]["velocity_tol"]            = 1e-9;
    config["newton"]["semi_implicit"]["enable"] = false;
    config["linear_system"]["tol_rate"]         = 1e-12;

    Scene            scene{config};
    vector<Vector3>  Vs   = {Vector3{0, 0, 0}, Vector3{0, -0.5, 0}};
    vector<Vector2i> Es   = {Vector2i{0, 1}};
    auto             mesh = linemesh(Vs, Es);
    label_surface(mesh);
    HookeanSpring{}.apply_to(mesh, 1.0_MPa, 1000.0, 0.01);
    view(*mesh.vertices().find<IndexT>(builtin::is_fixed))[0] = 1;
    view(*mesh.vertices().find<Vector3>(builtin::velocity))[1] = Vector3{0, -0.5, 0};
    auto [slot, rest_slot] = scene.objects().create("spring")->geometries().create(mesh);

    world.init(scene);
    REQUIRE(world.is_valid());
    while(world.frame() < frames)
    {
        world.advance();
        REQUIRE(world.is_valid());
    }
    world.retrieve();
    return slot->geometry().as<SimplicialComplex>()->positions().view()[1].y();
}

std::string case_path(const CubeCase& c, std::string_view name)
{
    return fmt::format("{}{}_{}_{}_{}/",
                       AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE),
                       name,
                       c.integrator,
                       c.pipeline,
                       c.fem ? "fem" : "abd");
}
}  // namespace

TEST_CASE("95_time_integrator_order", "[integrator]")
{
    const std::string integrator = GENERATE("bdf1", "bdf2", "newmark", "sdirk2");

    // Successive differences under step halving fall by 2^order.
    constexpr Float T = 0.08;
    const auto      path =
        fmt::format("{}order_{}/", AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE), integrator);
    Float y[3];
    for(int i = 0; i < 3; ++i)
    {
        const SizeT frames = SizeT{80} << i;
        y[i] = simulate_spring(path, integrator, T / frames, frames);
    }
    const Float order = std::log2(std::abs((y[0] - y[1]) / (y[1] - y[2])));
    CAPTURE(integrator, y[0], y[1], y[2], order);
    REQUIRE(order == Catch::Approx(integrator == "bdf1" ? 1.0 : 2.0).margin(0.25));
}

TEST_CASE("95_time_integrator_contact", "[integrator]")
{
    CubeCase c;
    c.integrator = GENERATE("bdf1", "bdf2", "newmark", "sdirk2");
    c.pipeline   = GENERATE("ipc", "al-ipc");
    c.fem        = GENERATE(false, true);
    CAPTURE(c.integrator, c.pipeline, c.fem);

    auto bounce = [](const vector<Vector3>& xs)
    {
        Float low = xs[0].y(), height = 0.0;
        for(auto& x : xs)
        {
            low    = std::min(low, x.y());
            height = std::max(height, x.y() - low);
        }
        return height;
    };

    SECTION("inelastic impact")
    {
        c.gap         = 0.1;
        const auto xs = simulate_cube(case_path(c, "drop"), c);
        for(auto& x : xs)
            REQUIRE(x.y() > 0.49 * CubeSize);
        // The contact absorbs the momentum of the bottom vertices only. The
        // elastic cube keeps at most half of the energy of the rest, a quarter
        // of the drop height.
        REQUIRE(bounce(xs) < (c.fem ? 0.3 * c.gap : 0.002));
        if(!c.fem)
            REQUIRE(xs.back().y() - 0.5 * CubeSize < 1.01 * d_hat(c.pipeline));
    }

    SECTION("restitution")
    {
        if(c.fem)
            return;  // restitution holds per vertex, not for an elastic body
        c.gap         = 0.2;
        c.restitution = 0.5;
        const auto xs = simulate_cube(case_path(c, "restitution"), c);
        REQUIRE(bounce(xs) == Catch::Approx(0.25 * c.gap).epsilon(0.3));
    }

    SECTION("sliding")
    {
        c.gap             = c.pipeline == "ipc" ? 0.0041 : d_hat(c.pipeline);
        c.vx              = 1.0;
        c.friction_mu     = 0.2;
        const auto  xs    = simulate_cube(case_path(c, "slide"), c);
        const Float d     = xs.back().x() - xs.front().x();
        const Float ideal = c.vx * c.vx / (2.0 * c.friction_mu * Gravity);
        CAPTURE(d, ideal);
        // AL-IPC can stop while its multipliers still change, which makes the
        // friction force of a frame less accurate.
        REQUIRE(d == Catch::Approx(ideal).epsilon(c.pipeline == "ipc" ? 0.15 : 0.6));
        for(auto& x : xs)
            REQUIRE(x.y() - 0.5 * CubeSize < 0.006);
    }
}

TEST_CASE("95_time_integrator_recover", "[integrator]")
{
    CubeCase c;
    c.integrator = GENERATE("bdf1", "bdf2", "newmark", "sdirk2");
    c.pipeline   = GENERATE("ipc", "al-ipc");
    c.fem        = GENERATE(false, true);
    CAPTURE(c.integrator, c.pipeline, c.fem);

    // The cube lands between the dump and the last frame.
    c.gap         = 0.02;
    c.vx          = 1.0;
    c.friction_mu = 0.2;
    c.frames      = 12;
    c.dump_frame  = 4;
    const auto xs = simulate_cube(case_path(c, "recover"), c);

    const SizeT repeated = c.frames - c.dump_frame;
    REQUIRE(xs.size() == c.frames + 1 + repeated);
    for(SizeT i = 1; i <= repeated; ++i)
    {
        const Vector3& first  = xs[c.dump_frame + i];
        const Vector3& second = xs[c.frames + i];
        CAPTURE(i, first.transpose(), second.transpose());
        REQUIRE((first - second).norm() < 1e-6);
    }
}
