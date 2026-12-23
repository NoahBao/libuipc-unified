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
    std::string integrator = "bdf1";
    std::string mode       = "unified";  // integrator/mode
    std::string filter     = "auto";     // integrator/velocity_filter/mode
    std::string affine_mass = "mass_and_stiffness";  // integrator/velocity_filter/affine_mass
    std::string pipeline    = "ipc";
    bool        fem         = false;
    Float       dt          = 0.01;
    Float       gap         = 0.0;  // from the bottom face to the ground
    Float       vx          = 0.0;
    Float       friction_mu = 0.0;
    Float       restitution = 0.0;
    Float       kappa       = 100.0_MPa;  // affine shape stiffness
    SizeT       frames      = 100;
    // dump here, finish, then recover and finish again (0: off)
    SizeT dump_frame = 0;
    // if set, the elastic energy of each frame
    vector<Float>* elastic_energies = nullptr;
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
    config["integrator"]["mode"]            = c.mode;
    config["integrator"]["velocity_filter"]["mode"]        = c.filter;
    config["integrator"]["velocity_filter"]["restitution"] = c.restitution;
    config["integrator"]["velocity_filter"]["affine_mass"] = c.affine_mass;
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
        AffineBodyConstitution{}.apply_to(cube, c.kappa);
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
            if(c.elastic_energies)
                c.elastic_energies->push_back(
                    world.features().find<EnergyReportFeature>()->energy().elastic);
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
Float simulate_spring(const std::string& output_path,
                      const std::string& integrator,
                      Float              dt,
                      SizeT              frames,
                      const std::string& mode = "unified")
{
    Engine engine{"cuda", output_path};
    World  world{engine};

    auto config                                 = test::Scene::default_config();
    config["dt"]                                = dt;
    config["gravity"]                           = Vector3{0, -Gravity, 0};
    config["contact"]["enable"]                 = false;
    config["integrator"]["type"]                = integrator;
    config["integrator"]["mode"]                = mode;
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
    return fmt::format("{}{}_{}{}{}_{}_{}/",
                       AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE),
                       name,
                       c.integrator,
                       c.mode == "naive" ? "_naive_" + c.filter : "",
                       c.affine_mass == "mass_and_stiffness" ? "" : "_" + c.affine_mass,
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

TEST_CASE("95_time_integrator_resting_load", "[integrator]")
{
    // The solve of a higher-order integrator pushes harder than the weight,
    // because its effective step is shorter than the step. The affine shape
    // must not take that push for a sustained load: before the velocity filter
    // removed the whole contact response from the history, a cube at rest held
    // 4x (Newmark) and 1.9x (SDIRK2) the elastic energy of BDF1.
    auto rest_energy = [](const std::string& integrator)
    {
        CubeCase c;
        c.integrator = integrator;
        c.kappa      = 1.0_MPa;
        c.gap        = 0.002;
        c.frames     = 150;
        vector<Float> energies;
        c.elastic_energies = &energies;
        simulate_cube(case_path(c, "rest"), c);
        // the mean over the last frames, past the landing
        Float sum = 0.0;
        for(SizeT i = energies.size() - 50; i < energies.size(); ++i)
            sum += energies[i];
        return sum / 50.0;
    };

    const Float bdf1 = rest_energy("bdf1");
    REQUIRE(bdf1 > 0.0);
    const std::string integrator = GENERATE("bdf2", "newmark", "sdirk2");
    const Float       energy     = rest_energy(integrator);
    CAPTURE(integrator, bdf1, energy);
    if(integrator == "newmark")
        REQUIRE(energy == Catch::Approx(bdf1).epsilon(0.05));
    // BDF2 balances a stiff shape with 9/8 of the load: (9/8)^2 the energy.
    else if(integrator == "bdf2")
        REQUIRE(energy < 1.35 * bdf1);
    // SDIRK2 has no exact rest state: its stages need different forces at
    // the same position, so the shape moves within the step.
    else
        REQUIRE(energy < 1.2 * bdf1);
}

TEST_CASE("95_time_integrator_collision_energy", "[integrator]")
{
    // A 1 m cube at 10 m/s hits a packed row of five. The velocity filter
    // takes the contact impulses from the contact forces at the end of the
    // solve, which match the momentum change only if the forces balance. The
    // semi-implicit early exit of IPC ends a solve before that, so the filter
    // turns it off. Without that, the total energy of this scene rose by
    // 4.3 kJ in one frame with BDF2 and 1.4 kJ with Newmark, and
    // wrecking_ball threw a cube 80 m high.
    const std::string integrator = GENERATE("bdf2", "newmark", "sdirk2");
    CAPTURE(integrator);
    const std::string output_path = AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE)
                                    + "collision_" + integrator + "/";

    Engine engine{"cuda", output_path};
    World  world{engine};

    auto config                             = test::Scene::default_config();
    config["gravity"]                       = Vector3{0, -Gravity, 0};
    config["contact"]["enable"]             = true;
    config["contact"]["d_hat"]              = d_hat("ipc");
    config["contact"]["friction"]["enable"] = true;
    config["integrator"]["type"]            = integrator;
    // Tight tolerances keep the ordinary check from ending a solve before the
    // semi-implicit exit could, as the rest of a large scene does.
    config["newton"]["velocity_tol"]  = 1e-9;
    config["newton"]["transrate_tol"] = 1e-9;
    REQUIRE(config["newton"]["semi_implicit"]["enable"].get<IndexT>() == 1);
    test::Scene::dump_config(config, output_path);

    Scene scene{config};
    scene.contact_tabular().default_model(0.5, 20.0_GPa);

    auto cube = SimplicialComplexIO{}.read(
        fmt::format("{}{}", AssetDir::tetmesh_path(), "cube.msh"));
    label_surface(cube);
    label_triangle_orient(cube);
    AffineBodyConstitution{}.apply_to(cube, 1.0_MPa);
    Float min_y = cube.positions().view()[0].y();
    Float min_x = cube.positions().view()[0].x();
    Float max_x = min_x;
    for(auto& p : cube.positions().view())
    {
        min_y = std::min(min_y, p.y());
        min_x = std::min(min_x, p.x());
        max_x = std::max(max_x, p.x());
    }
    const Float size = max_x - min_x;

    auto object = scene.objects().create("cubes");
    for(int i = 0; i < 6; ++i)
    {
        SimplicialComplex c = cube;
        view(c.transforms())[0].block<3, 1>(0, 3) =
            Vector3{1.02 * size * i, 0.002 - min_y, 0.0};
        if(i == 0)
            view(*c.instances().find<Matrix4x4>(builtin::velocity))[0](0, 3) = 10.0;
        object->geometries().create(c);
    }
    object->geometries().create(ground(0.0));

    world.init(scene);
    REQUIRE(world.is_valid());
    auto energy = [&]
    { return world.features().find<EnergyReportFeature>()->energy(); };
    const SceneEnergy start = energy();
    REQUIRE(start.kinetic > 0.0);

    Float previous = start.total();
    for(SizeT frame = 1; frame <= 100; ++frame)
    {
        world.advance();
        REQUIRE(world.is_valid());
        world.retrieve();
        const Float total = energy().total();
        CAPTURE(frame, start.kinetic, previous, total);
        // Newmark, which does not damp, rose by at most 11 J.
        REQUIRE(total < previous + 0.01 * start.kinetic);
        previous = total;
    }
}

TEST_CASE("95_time_integrator_landing", "[integrator]")
{
    // hello_affine_body: a tetrahedron lands on the apex of a fixed one.
    // Newmark does not damp the stiff shape modes, so after the landing the
    // shape velocity rings, changing sign every step while the shape barely
    // moves. The velocity filter took that velocity at the contact point for
    // an approach and pushed the whole body away from the support: the total
    // energy rose by 220 J in one frame and the body jumped. The filter now
    // measures an affine body through (M + tau^2 K)^-1 M, its motion over a
    // step.
    const std::string integrator = GENERATE("bdf2", "newmark", "sdirk2");
    CAPTURE(integrator);
    const std::string output_path = AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE)
                                    + "landing_" + integrator + "/";

    Engine engine{"cuda", output_path};
    World  world{engine};

    auto config                  = test::Scene::default_config();
    config["gravity"]            = Vector3{0, -Gravity, 0};
    config["contact"]["enable"]  = true;
    config["integrator"]["type"] = integrator;
    test::Scene::dump_config(config, output_path);

    Scene scene{config};
    scene.contact_tabular().default_model(0.5, 1.0_GPa);

    vector<Vector3>   Vs   = {Vector3{0, 1, 0},
                              Vector3{0, 0, 1},
                              Vector3{-std::sqrt(3) / 2, 0, -0.5},
                              Vector3{std::sqrt(3) / 2, 0, -0.5}};
    vector<Vector4i>  Ts   = {Vector4i{0, 1, 2, 3}};
    SimplicialComplex base = tetmesh(Vs, Ts);
    AffineBodyConstitution{}.apply_to(base, 100.0_MPa);
    label_surface(base);
    label_triangle_orient(base);

    SimplicialComplex falling = base;
    for(auto& p : view(falling.positions()))
        p += Vector3::UnitY() * 1.3;
    SimplicialComplex fixed                                     = base;
    view(*fixed.instances().find<IndexT>(builtin::is_fixed))[0] = 1;

    auto object = scene.objects().create("tets");
    object->geometries().create(falling);
    object->geometries().create(fixed);

    world.init(scene);
    REQUIRE(world.is_valid());
    auto energy = [&]
    { return world.features().find<EnergyReportFeature>()->energy(); };
    const Float start = energy().total();
    REQUIRE(start > 0.0);

    // It lands at frame 25.
    Float previous = start;
    for(SizeT frame = 1; frame <= 60; ++frame)
    {
        world.advance();
        REQUIRE(world.is_valid());
        world.retrieve();
        const Float total = energy().total();
        CAPTURE(frame, start, previous, total);
        // With the fix, Newmark rises by at most 2.4 J.
        REQUIRE(total < previous + 0.01 * start);
        previous = total;
    }
}

TEST_CASE("95_time_integrator_naive", "[integrator]")
{
    // integrator/mode "naive" keeps the update rules but scales the forces by
    // h^2, uses the conventional velocity filter and corrects no history.
    const std::string integrator = GENERATE("bdf1", "bdf2", "newmark", "sdirk2");
    CAPTURE(integrator);
    const auto path =
        fmt::format("{}naive_{}/", AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE), integrator);

    SECTION("stiffness")
    {
        // A mass at rest on a spring sags by its weight over the stiffness.
        // The naive stage problem holds it with h^2 / tau^2 of the force, so
        // the material acts (h / tau)^2 stiffer. Newmark does not settle.
        if(integrator == "newmark")
            return;
        constexpr Float RestY = -0.5;
        const Float sag = RestY - simulate_spring(path + "bdf1/", "bdf1", 0.01, 200);
        const Float naive = RestY - simulate_spring(path, integrator, 0.01, 200, "naive");
        constexpr Float Xi     = 1.0 - 1.0 / 1.4142135623730951;
        const Float     factor = integrator == "bdf1" ? 1.0 :
                                 integrator == "bdf2" ? 4.0 / 9.0 :
                                                        Xi * Xi;
        CAPTURE(sag, naive, factor);
        REQUIRE(sag > 0.0);
        REQUIRE(naive == Catch::Approx(factor * sag).epsilon(0.03));
    }

    auto bounce = [&](const std::string& filter,
                      Float              restitution,
                      const std::string& affine_mass = "mass_and_stiffness")
    {
        CubeCase c;
        c.integrator  = integrator;
        c.mode        = "naive";
        c.filter      = filter;
        c.restitution = restitution;
        c.affine_mass = affine_mass;
        c.gap         = 0.1;
        const auto xs =
            simulate_cube(case_path(c, restitution > 0.0 ? "bounce" : "drop"), c);
        Float low = xs[0].y(), height = 0.0;
        for(auto& x : xs)
        {
            low    = std::min(low, x.y());
            height = std::max(height, x.y() - low);
        }
        return height;
    };

    SECTION("no filter")
    {
        // The higher-order integrators rebound at zero restitution: BDF2 and
        // SDIRK2 by about 0.8 of the drop height, Newmark above it.
        const Float height = bounce("off", 0.0);
        CAPTURE(height);
        if(integrator == "bdf1")
            REQUIRE(height < 0.002);
        else
            REQUIRE(height > 0.05);
    }

    SECTION("conventional filter")
    {
        // The filter sets the normal velocity of a loaded contact to the
        // restitution of the approach predicted from the start of the step.
        // At zero restitution it stops the cube with every integrator here,
        // because the barrier keeps the contact loaded while the history
        // pushes the cube back up.
        const Float stop = bounce("auto", 0.0);
        CAPTURE(stop);
        REQUIRE(stop < 0.002);
        // BDF1 keeps no history, so it rebounds to e^2 of the drop. BDF2
        // (0.2 m) and Newmark gain energy from the uncorrected history.
        if(integrator == "bdf1")
        {
            const Float height = bounce("auto", 0.5);
            CAPTURE(height);
            REQUIRE(height == Catch::Approx(0.25 * 0.1).epsilon(0.3));
            // Through the mass alone, the filter meets its contact target
            // mostly through shape velocity, which the next solve damps, so
            // the stiff cube barely rebounds.
            const Float mass_height = bounce("auto", 0.5, "mass");
            CAPTURE(mass_height);
            REQUIRE(mass_height < 0.5 * height);
            // The diagonal of K is enough for a cube that lands flat, which
            // does not rotate.
            const Float diagonal_height = bounce("auto", 0.5, "mass_and_diagonal_stiffness");
            CAPTURE(diagonal_height);
            REQUIRE(diagonal_height == Catch::Approx(height).epsilon(0.1));
        }
    }
}
