#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/affine_body_constitution.h>
#include <uipc/constitution/soft_transform_constraint.h>
#include <uipc/constitution/stable_neo_hookean.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <optional>
#include <sstream>

namespace
{
using namespace uipc;
using namespace uipc::core;
using namespace uipc::geometry;
using namespace uipc::constitution;

constexpr Float Gravity  = 9.8;
constexpr Float CubeSize = 0.2;
constexpr Float Density  = 1000.0;
constexpr Float Mass     = Density * CubeSize * CubeSize * CubeSize;

struct CubeCase
{
    std::string integrator  = "bdf1";
    std::string pipeline    = "ipc";
    bool        fem         = false;
    Float       gap         = 1.0;  // from the bottom face to the ground
    Float       vx          = 0.0;
    Float       friction_mu = 0.0;
    Float       resistance  = 1e9;  // < 0: adaptive
    bool        constraint  = false;
    bool        report      = true;
    SizeT       frames      = 20;
};

struct CubeResult
{
    vector<SceneEnergy> energies;
    vector<Vector3>     positions;  // of one vertex, per frame
    std::string         csv;
};

CubeResult simulate_cube(const std::string& output_path, const CubeCase& c)
{
    Engine engine{"cuda", output_path};
    World  world{engine};

    auto config                             = test::Scene::default_config();
    config["gravity"]                       = Vector3{0, -Gravity, 0};
    config["contact"]["d_hat"]              = c.pipeline == "ipc" ? 0.01 : 1e-4;
    config["contact"]["friction"]["enable"] = c.friction_mu > 0.0;
    config["contact"]["constitution"]       = c.pipeline;
    config["integrator"]["type"]            = c.integrator;
    test::Scene::dump_config(config, output_path);

    Scene scene{config};
    scene.contact_tabular().default_model(c.friction_mu, c.resistance);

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
        StableNeoHookean{}.apply_to(cube, ElasticModuli::youngs_poisson(1.0_MPa, 0.4), Density);
        for(auto& p : view(cube.positions()))
            p += offset;
        for(auto& v : view(*cube.vertices().find<Vector3>(builtin::velocity)))
            v = Vector3{c.vx, 0.0, 0.0};
    }
    else
    {
        AffineBodyConstitution{}.apply_to(cube, 100.0_MPa, Density);
        if(c.constraint)
        {
            SoftTransformConstraint{}.apply_to(cube, Vector2{100.0, 100.0});
        }
        view(cube.transforms())[0].block<3, 1>(0, 3) = offset;
        view(*cube.instances().find<Matrix4x4>(builtin::velocity))[0](0, 3) = c.vx;
    }

    auto object            = scene.objects().create("cube");
    auto [slot, rest_slot] = object->geometries().create(cube);
    object->geometries().create(ground(0.0));
    if(c.constraint)
        scene.animator().insert(
            *object,
            [](Animation::UpdateInfo& info)
            {
                auto* geo = info.geo_slots()[0]->geometry().as<SimplicialComplex>();
                view(*geo->instances().find<IndexT>(builtin::is_constrained))[0] = 1;
                view(*geo->instances().find<Matrix4x4>(builtin::aim_transform))[0] =
                    geo->transforms().view()[0];
            });

    world.init(scene);
    REQUIRE(world.is_valid());

    CubeResult R;
    auto       csv_path = fmt::format("{}energy.csv", output_path);
    auto       feature  = world.features().find<EnergyReportFeature>();
    REQUIRE(feature);
    std::optional<EnergyRecorder> recorder;
    if(c.report)
        recorder.emplace(world, scene, csv_path);

    auto record = [&]
    {
        world.retrieve();
        auto*           geo = slot->geometry().as<SimplicialComplex>();
        const Matrix4x4 T   = geo->transforms().view()[0];
        R.positions.push_back(T.block<3, 3>(0, 0) * geo->positions().view()[0]
                              + T.block<3, 1>(0, 3));
        if(c.report)
        {
            recorder->record();
            R.energies.push_back(feature->energy());
        }
    };
    record();
    while(world.frame() < c.frames)
    {
        world.advance();
        REQUIRE(world.is_valid());
        record();
    }
    if(c.report)
    {
        std::stringstream ss;
        ss << std::ifstream{csv_path}.rdbuf();
        R.csv = ss.str();
    }
    return R;
}

std::string case_path(std::string_view name)
{
    return fmt::format("{}{}/", AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE), name);
}

bool near(Float a, Float b, Float rel)
{
    return std::abs(a - b) <= rel * std::max(std::abs(a), std::abs(b));
}
}  // namespace

TEST_CASE("96_energy_report_free_fall", "[energy]")
{
    const bool fem = GENERATE(false, true);
    CAPTURE(fem);

    CubeCase c;
    c.fem        = fem;
    c.integrator = "newmark";
    c.vx         = 2.0;
    c.frames     = 30;
    auto R = simulate_cube(case_path(fmt::format("free_fall_{}", fem ? "fem" : "abd")), c);

    // Initial state
    const auto& E0 = R.energies.front();
    CHECK(near(E0.kinetic, 0.5 * Mass * c.vx * c.vx, 1e-6));
    CHECK(near(E0.gravity, Mass * Gravity * (c.gap + 0.5 * CubeSize), 1e-6));

    CHECK(std::abs(E0.elastic) < 1e-9);

    // The trapezoidal rule keeps the energy of a ballistic motion. The first
    // step has no history and is BDF1.
    for(auto&& [i, E] : enumerate(R.energies))
    {
        CAPTURE(i);
        const Float t  = 0.01 * i;
        const Float vy = Gravity * t;
        CHECK(near(E.kinetic, 0.5 * Mass * (c.vx * c.vx + vy * vy), 1e-4));
        CHECK((i == 0 || near(E.total(), R.energies[1].total(), 1e-9)));
        CHECK(E.contact == 0.0);
        CHECK(E.friction == 0.0);
        CHECK(E.joint + E.constraint + E.stitch == 0.0);
    }

    // One header and one row per frame, the initial state included
    CHECK(std::ranges::count(R.csv, '\n') == static_cast<std::ptrdiff_t>(c.frames) + 2);
    CHECK(R.csv.starts_with("frame,time,kinetic,"));
    CHECK(R.csv.find("\n0,0,") != std::string::npos);
    CHECK(R.csv.find("\n30,0.3,") != std::string::npos);
}

TEST_CASE("96_energy_report_contact", "[energy]")
{
    CubeCase c;
    c.fem         = GENERATE(false, true);
    c.resistance  = GENERATE(1e9, -1.0);
    c.gap         = 0.005;  // in contact from the start
    c.vx          = 1.0;
    c.friction_mu = 0.3;
    CAPTURE(c.fem, c.resistance);
    auto name = fmt::format("contact_{}_{}",
                            c.fem ? "fem" : "abd",
                            c.resistance > 0 ? "fixed" : "adaptive");
    auto R    = simulate_cube(case_path(name), c);

    // The barrier already stores energy in the initial state.
    CHECK(R.energies.front().contact > 0.0);
    CHECK(R.energies.front().friction == 0.0);
    CHECK(std::ranges::any_of(R.energies,
                              [](auto& E) { return E.friction > 0.0; }));
    for(auto& E : R.energies)
    {
        CHECK(std::isfinite(E.total()));
        CHECK(E.contact >= 0.0);
        CHECK(E.elastic > -1e-9);
    }

    // The report must not change the simulation, up to the rounding of sums
    // whose order differs between identical runs.
    c.report  = false;
    auto base = simulate_cube(case_path(name + "_no_report"), c);
    REQUIRE(base.positions.size() == R.positions.size());
    for(SizeT i = 0; i < R.positions.size(); ++i)
    {
        CAPTURE(i);
        CHECK((R.positions[i] - base.positions[i]).norm() < 1e-12);
    }
}

TEST_CASE("96_energy_report_al_ipc", "[energy]")
{
    CubeCase c;
    c.pipeline    = "al-ipc";
    c.gap         = 0.01;
    c.vx          = 1.0;
    c.friction_mu = 0.3;
    auto R        = simulate_cube(case_path("al_ipc"), c);
    for(auto& E : R.energies)
    {
        CHECK(std::isfinite(E.total()));
        CHECK(E.kinetic >= 0.0);
        CHECK(E.contact == 0.0);
        CHECK(E.friction == 0.0);
    }
}

TEST_CASE("96_energy_report_constraint", "[energy]")
{
    CubeCase c;
    c.constraint = true;
    auto R       = simulate_cube(case_path("constraint"), c);
    CHECK(R.energies.front().constraint == 0.0);
    CHECK(R.energies.back().constraint > 0.0);
}
