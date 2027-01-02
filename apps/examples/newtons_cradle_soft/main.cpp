// A soft-body Newton's cradle: a row of elastic (finite-element) balls, each
// hung from two strings in a V, as in a desk cradle. The V keeps each ball
// swinging in the plane of the row. The leftmost balls start raised and are
// let go; they swing down and strike the row, and the impact passes through
// the balls at rest, as an elastic wave, to the ball at the far end.
//
// Each string is a chain of Hookean springs from a fixed anchor down to a
// junction above its ball. From the junction, short springs fan out to the
// surface vertices of a cap on top of the ball and are stitched to them, so
// the ball's weight is spread over the cap instead of hanging from one
// vertex. The strings take no part in contact.
//
// The cradle is described in cradle_soft.json next to this file, or in the
// file given by --cradle <file>. Scene settings come from config.json or
// --config <file>, as in the other examples.

#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/stable_neo_hookean.h>
#include <uipc/constitution/hookean_spring.h>
#include <uipc/constitution/soft_vertex_stitch.h>
#include <uipc/builtin/attribute_name.h>
#include <filesystem>
#include <fstream>
#include <numbers>

namespace
{
using namespace uipc;

[[noreturn]] void cradle_error(const std::string& message)
{
    fmt::println(stderr, "Cradle file error: {}", message);
    std::exit(1);
}

struct Cradle
{
    int   balls       = 5;
    int   lifted      = 1;     // balls raised, counted from the left
    Float lift_angle  = 30.0;  // degrees from the vertical
    Float ball_radius = 2.0;   // m
    Float length      = 6.34;  // m, from the strings' anchors to a ball's centre
    Float ball_gap    = 0.1;   // m between neighbouring balls at rest
    Float top         = 10.0;  // m, height of the anchors
    Float ball_density       = 1000.0;  // kg/m^3
    Float youngs_modulus     = 20.0;    // MPa, of the balls
    Float poisson_ratio      = 0.45;
    Float string_spread      = 2.0;   // m, anchors this far in front of and behind the row
    int   string_segments    = 8;     // springs per string, anchor to junction
    Float string_stiffness   = 50.0;  // GPa, Young's modulus of the strings
    Float string_radius      = 0.05;  // m
    Float string_density     = 1000.0;  // kg/m^3
    Float harness_height     = 0.8;     // m, junction above the top of the ball
    Float harness_cap_angle  = 25.0;    // degrees, cap of stitched vertices
    Float stitch_stiffness   = 1e8;     // N/m, per stitched vertex
    int   frames             = 800;
    // tet mesh of a ball, a unit sphere: a file in the tetmesh assets
    // folder, or an absolute path
    std::string ball_mesh = "sphere.msh";
};

Cradle read_cradle(const std::string& path)
{
    std::ifstream ifs{path};
    if(!ifs)
        cradle_error(fmt::format("cannot open {}.", path));
    Json j = Json::parse(ifs, nullptr, false, true);
    if(j.is_discarded() || !j.is_object())
        cradle_error(fmt::format("{} is not a valid JSON object.", path));

    Cradle c;
    try
    {
        c.balls             = j.value("balls", c.balls);
        c.lifted            = j.value("lifted", c.lifted);
        c.lift_angle        = j.value("lift_angle", c.lift_angle);
        c.ball_radius       = j.value("ball_radius", c.ball_radius);
        c.length            = j.value("length", c.length);
        c.ball_gap          = j.value("ball_gap", c.ball_gap);
        c.top               = j.value("top", c.top);
        c.ball_density      = j.value("ball_density", c.ball_density);
        c.youngs_modulus    = j.value("youngs_modulus", c.youngs_modulus);
        c.poisson_ratio     = j.value("poisson_ratio", c.poisson_ratio);
        c.string_spread     = j.value("string_spread", c.string_spread);
        c.string_segments   = j.value("string_segments", c.string_segments);
        c.string_stiffness  = j.value("string_stiffness", c.string_stiffness);
        c.string_radius     = j.value("string_radius", c.string_radius);
        c.string_density    = j.value("string_density", c.string_density);
        c.harness_height    = j.value("harness_height", c.harness_height);
        c.harness_cap_angle = j.value("harness_cap_angle", c.harness_cap_angle);
        c.stitch_stiffness  = j.value("stitch_stiffness", c.stitch_stiffness);
        c.frames            = j.value("frames", c.frames);
        c.ball_mesh         = j.value("ball_mesh", c.ball_mesh);
    }
    catch(const std::exception& e)
    {
        cradle_error(fmt::format("{}: {}", path, e.what()));
    }

    if(c.balls < 1 || c.string_segments < 1 || c.frames < 1)
        cradle_error("\"balls\", \"string_segments\" and \"frames\" must be at least 1.");
    if(c.lifted < 0 || c.lifted > c.balls)
        cradle_error("\"lifted\" must be between 0 and the number of balls.");
    if(c.lift_angle < 0 || c.lift_angle >= 90)
        cradle_error("\"lift_angle\" must be at least 0 and below 90 degrees.");
    if(c.harness_cap_angle <= 0 || c.harness_cap_angle >= 90)
        cradle_error("\"harness_cap_angle\" must be above 0 and below 90 degrees.");
    if(c.poisson_ratio <= -1 || c.poisson_ratio >= 0.5)
        cradle_error("\"poisson_ratio\" must be above -1 and below 0.5.");
    for(auto [name, value] : {std::pair{"ball_radius", c.ball_radius},
                              std::pair{"ball_gap", c.ball_gap},
                              std::pair{"ball_density", c.ball_density},
                              std::pair{"youngs_modulus", c.youngs_modulus},
                              std::pair{"string_spread", c.string_spread},
                              std::pair{"string_stiffness", c.string_stiffness},
                              std::pair{"string_radius", c.string_radius},
                              std::pair{"string_density", c.string_density},
                              std::pair{"harness_height", c.harness_height},
                              std::pair{"stitch_stiffness", c.stitch_stiffness}})
        if(value <= 0)
            cradle_error(fmt::format("\"{}\" must be positive.", name));
    if(c.length <= c.ball_radius + c.harness_height)
        cradle_error("\"length\" must exceed ball_radius plus harness_height.");
    return c;
}
}  // namespace

int main(int argc, char** argv)
{
    using namespace uipc;
    using namespace uipc::core;
    using namespace uipc::geometry;
    using namespace uipc::constitution;

    logger::set_level(spdlog::level::info);

    std::string tetmesh_dir{AssetDir::tetmesh_path()};
    auto this_output_path = AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE);
    auto this_folder      = AssetDir::folder(UIPC_RELATIVE_SOURCE_FILE);

    // Take --cradle <file> out of the arguments; the rest go to the config helper.
    std::string        cradle_path = fmt::format("{}cradle_soft.json", this_folder);
    std::vector<char*> args{argv[0]};
    for(int i = 1; i < argc; ++i)
    {
        if(std::string_view{argv[i]} == "--cradle")
        {
            if(i + 1 >= argc)
                cradle_error("--cradle needs a file path.");
            cradle_path = argv[++i];
        }
        else
            args.push_back(argv[i]);
    }
    const Cradle cradle = read_cradle(cradle_path);
    logger::info("Cradle file: {}", cradle_path);

    Engine engine{"cuda", this_output_path};
    World  world{engine};

    auto config                             = Scene::default_config();
    config["gravity"]                       = Vector3{0, -9.8, 0};
    // An impact crosses a 4 m ball of 20 MPa in about 0.03 s; a smaller step
    // than the rigid cradle's 0.01 resolves the elastic wave through it.
    config["dt"]                            = 0.005;
    config["contact"]["enable"]             = true;
    config["contact"]["friction"]["enable"] = true;
    config["contact"]["d_hat"]              = 0.01;
    config["line_search"]["max_iter"]       = 8;
    config["integrator"]["type"] = "bdf2";  // "bdf1", "bdf2", "newmark" or "sdirk2"
    // The balls are elastic, so they rebound through their own deformation;
    // the contacts themselves stay inelastic (the default restitution 0).
    // Settings in config.json next to this file, or in --config <file>,
    // override the ones above without recompiling.
    // Coefficient of friction of every contact; config.json may set "friction".
    Float friction = 0.01;
    test::Scene::apply_config_file(
        config, this_folder, static_cast<int>(args.size()), args.data(), &friction);
    test::Scene::dump_config(config, this_output_path);

    if(cradle.ball_gap <= config["contact"]["d_hat"].get<Float>())
        logger::warn(
            "ball_gap {} is not above d_hat; the balls start inside the "
            "contact distance and will be pushed apart.",
            cradle.ball_gap);

    Scene scene{config};
    {
        StableNeoHookean snh;
        HookeanSpring    spring;
        SoftVertexStitch stitch;

        // The balls touch each other and the ground; the strings touch
        // nothing (their ends sit on the balls' surfaces).
        auto& tabular = scene.contact_tabular();
        tabular.default_model(friction, 20.0_GPa);
        auto default_element = tabular.default_element();
        auto ball_element    = tabular.create("ball");
        auto string_element  = tabular.create("string");
        tabular.insert(ball_element, ball_element, friction, 20.0_GPa);
        tabular.insert(string_element, string_element, 0.0, 0.0, false);
        tabular.insert(string_element, ball_element, 0.0, 0.0, false);
        tabular.insert(string_element, default_element, 0.0, 0.0, false);

        SimplicialComplexIO io;
        const bool ball_is_path = std::filesystem::path{cradle.ball_mesh}.is_absolute();
        const SimplicialComplex unit_ball =
            io.read(ball_is_path ? cradle.ball_mesh : tetmesh_dir + cradle.ball_mesh);
        const auto unit_positions = unit_ball.positions().view();

        const Float R       = cradle.ball_radius;
        const Float spacing = 2 * R + cradle.ball_gap;
        const Float cap_cos = std::cos(cradle.harness_cap_angle * std::numbers::pi / 180.0);
        const auto moduli = ElasticModuli::youngs_poisson(cradle.youngs_modulus * 1.0_MPa,
                                                          cradle.poisson_ratio);

        auto ball_obj   = scene.objects().create("balls");
        auto string_obj = scene.objects().create("strings");
        auto stitch_obj = scene.objects().create("stitches");

        for(int i = 0; i < cradle.balls; ++i)
        {
            // The ball hangs at angle theta from the vertical, about the line
            // through the two anchors; raised balls swing out to the left (-x).
            const Float theta =
                i < cradle.lifted ? cradle.lift_angle * std::numbers::pi / 180.0 : 0.0;
            const Vector3 pivot{(i - (cradle.balls - 1) / 2.0) * spacing, cradle.top, 0};
            const Vector3 down{std::sin(-theta), -std::cos(theta), 0};
            const Vector3 centre = pivot + cradle.length * down;

            // The ball: the unit sphere scaled and moved into place.
            SimplicialComplex ball = unit_ball;
            {
                auto pos = view(ball.positions());
                for(SizeT v = 0; v < pos.size(); ++v)
                    pos[v] = centre + R * unit_positions[v];
            }
            label_surface(ball);
            label_triangle_orient(ball);
            snh.apply_to(ball, moduli, cradle.ball_density);
            ball_element.apply_to(ball);

            // The cap: surface vertices within the cap angle of the point
            // where the strings pull, the top along the hanging direction.
            vector<IndexT> cap;
            for(SizeT v = 0; v < unit_positions.size(); ++v)
            {
                const Vector3& p = unit_positions[v];
                if(p.norm() > 0.999 && p.dot(-down) >= cap_cos)
                    cap.push_back(static_cast<IndexT>(v));
            }
            if(cap.empty())
                cradle_error("the harness cap holds no surface vertex; raise harness_cap_angle.");

            // The strings: two chains of springs from the anchors to the
            // junction, then one spring from the junction to each cap vertex.
            const Vector3 junction = centre + (R + cradle.harness_height) * (-down);
            vector<Vector3>  Vs;
            vector<Vector2i> Es;
            const IndexT     j = 0;
            Vs.push_back(junction);
            vector<IndexT> anchors;
            for(Float side : {-1.0, 1.0})
            {
                const Vector3 anchor = pivot + side * cradle.string_spread * Vector3::UnitZ();
                IndexT        prev   = j;
                for(int s = 1; s <= cradle.string_segments; ++s)
                {
                    const Float t = Float(s) / cradle.string_segments;
                    Vs.push_back(junction + t * (anchor - junction));
                    const IndexT cur = static_cast<IndexT>(Vs.size() - 1);
                    Es.push_back(Vector2i{prev, cur});
                    prev = cur;
                }
                anchors.push_back(prev);
            }
            vector<Vector2i> stitched;  // (string vertex, ball vertex)
            {
                const auto ball_pos = ball.positions().view();
                for(IndexT v : cap)
                {
                    Vs.push_back(ball_pos[v]);
                    const IndexT end = static_cast<IndexT>(Vs.size() - 1);
                    Es.push_back(Vector2i{j, end});
                    stitched.push_back(Vector2i{end, v});
                }
            }
            SimplicialComplex strings = linemesh(Vs, Es);
            label_surface(strings);
            spring.apply_to(strings,
                            cradle.string_stiffness * 1.0_GPa,
                            cradle.string_density,
                            cradle.string_radius);
            string_element.apply_to(strings);
            {
                auto is_fixed = strings.vertices().find<IndexT>(builtin::is_fixed);
                if(!is_fixed)
                    is_fixed = strings.vertices().create<IndexT>(builtin::is_fixed, 0);
                auto fixed = view(*is_fixed);
                for(IndexT a : anchors)
                    fixed[a] = 1;
            }

            auto [ball_slot, ball_rest_slot]     = ball_obj->geometries().create(ball);
            auto [string_slot, string_rest_slot] = string_obj->geometries().create(strings);
            stitch_obj->geometries().create(stitch.create_geometry(
                {string_slot, ball_slot}, stitched, cradle.stitch_stiffness));
        }

        auto ground_obj = scene.objects().create("ground");
        ground_obj->geometries().create(
            geometry::ground(cradle.top - cradle.length - R - 1.0));
    }

    logger::info("Coefficient of friction: {}", friction);
    logger::info("Soft cradle: {} balls, {} raised by {} degrees, Young's modulus {} MPa",
                 cradle.balls,
                 cradle.lifted,
                 cradle.lift_angle,
                 cradle.youngs_modulus);

    world.init(scene);
    if(!world.is_valid())
    {
        fmt::println(stderr, "The scene failed its checks; see the log above.");
        return 1;
    }
    SceneIO sio{scene};
    sio.write_surface(fmt::format("{}scene_surface{}.obj", this_output_path, 0));
    EnergyRecorder energy{world, scene, fmt::format("{}energy.csv", this_output_path)};
    energy.record();  // initial state

    while(world.frame() < static_cast<SizeT>(cradle.frames))
    {
        world.advance();
        if(!world.is_valid())
        {
            fmt::println(stderr,
                         "The simulation failed at frame {}; see the log above.",
                         world.frame());
            return 1;
        }
        world.retrieve();
        sio.write_surface(
            fmt::format("{}scene_surface{}.obj", this_output_path, world.frame()));
        energy.record();
        fmt::println("frame: {}", world.frame());
    }
}
