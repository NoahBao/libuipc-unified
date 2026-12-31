// A Newton's cradle: a row of balls, each hanging from a chain of links as in
// the wrecking_ball example. The leftmost balls start raised on straight
// chains and are let go; they swing down and strike the row, and the impact
// passes through the balls at rest to the ball at the far end.
//
// The cradle is described in cradle.json next to this file, or in the file
// given by --cradle <file>. Scene settings come from config.json or
// --config <file>, as in the other examples. The contact velocity filter's
// restitution defaults to 1 here, so collisions are elastic.

#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/affine_body_constitution.h>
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
    int   balls        = 5;
    int   lifted       = 1;     // balls raised, counted from the left
    Float lift_angle   = 30.0;  // degrees from the vertical
    int   links        = 4;     // links per chain, counting the fixed top link
    Float ball_gap     = 0.1;   // m between neighbouring balls at rest
    Float top          = 10.0;  // m, height of the fixed top links
    Float ball_density = 1000.0;  // kg/m^3
    Float link_density = 1000.0;  // kg/m^3
    Float stiffness    = 100.0;   // MPa, kappa of every body
    int   frames       = 1000;
    // restitution of the contacts of a link with a link or a ball's loop
    Float chain_restitution = 0.0;
    // tet mesh of a ball: a file in the tetmesh assets folder, or a path
    std::string ball_mesh = "ball_fine.msh";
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
        c.balls        = j.value("balls", c.balls);
        c.lifted       = j.value("lifted", c.lifted);
        c.lift_angle   = j.value("lift_angle", c.lift_angle);
        c.links        = j.value("links", c.links);
        c.ball_gap     = j.value("ball_gap", c.ball_gap);
        c.ball_density = j.value("ball_density", c.ball_density);
        c.link_density = j.value("link_density", c.link_density);
        c.stiffness    = j.value("stiffness", c.stiffness);
        c.top          = j.value("top", c.top);
        c.frames       = j.value("frames", c.frames);
        c.ball_mesh    = j.value("ball_mesh", c.ball_mesh);
        c.chain_restitution = j.value("chain_restitution", c.chain_restitution);
    }
    catch(const std::exception& e)
    {
        cradle_error(fmt::format("{}: {}", path, e.what()));
    }

    if(c.balls < 1 || c.links < 1 || c.frames < 1)
        cradle_error("\"balls\", \"links\" and \"frames\" must be at least 1.");
    if(c.lifted < 0 || c.lifted > c.balls)
        cradle_error("\"lifted\" must be between 0 and the number of balls.");
    if(c.lift_angle < 0 || c.lift_angle >= 90)
        cradle_error("\"lift_angle\" must be at least 0 and below 90 degrees.");
    if(c.ball_gap <= 0 || c.ball_density <= 0 || c.link_density <= 0 || c.stiffness <= 0)
        cradle_error("\"ball_gap\", the densities and \"stiffness\" must be positive.");
    if(c.chain_restitution < 0 || c.chain_restitution > 1)
        cradle_error("\"chain_restitution\" must be between 0 and 1.");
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
    std::string        cradle_path = fmt::format("{}cradle.json", this_folder);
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
    config["dt"]                            = 0.01;
    config["contact"]["enable"]             = true;
    config["contact"]["friction"]["enable"] = true;
    config["contact"]["d_hat"]              = 0.01;
    config["line_search"]["max_iter"]       = 8;
    config["integrator"]["type"] = "bdf1";  // "bdf1", "bdf2", "newmark" or "sdirk2"
    // Elastic collisions, as in a real cradle. With the default of 0 the
    // balls would stick together after each impact.
    config["integrator"]["velocity_filter"]["restitution"] = 1.0;
    // A ball has many contact rows (the facets touching its neighbour and
    // its loop on the chain), and the filter divides each body's response
    // among its rows; the 32 t balls on 0.1 t links converge very slowly.
    // At the default 16 sweeps two colliding balls kept 49% of their
    // kinetic energy at restitution 1, the same as at 0; 256 kept 79%.
    config["integrator"]["velocity_filter"]["sweeps"] = 256;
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
        AffineBodyConstitution abd;
        // The balls collide with the scene's restitution. The links and the
        // balls' loops get their own: a light link rattling in its joint at
        // restitution 1 gains energy step after step.
        auto& tabular = scene.contact_tabular();
        tabular.default_model(friction, 20.0_GPa);
        auto link_element = tabular.create("link");
        auto ball_element = tabular.create("ball");
        const Json chain_config{{"restitution", cradle.chain_restitution}};
        tabular.insert(link_element, link_element, friction, 20.0_GPa, true, chain_config);
        tabular.insert(link_element, ball_element, friction, 20.0_GPa, true, chain_config);
        tabular.insert(ball_element, ball_element, friction, 20.0_GPa);

        SimplicialComplexIO io;
        const bool ball_is_path = std::filesystem::path{cradle.ball_mesh}.is_absolute();
        auto ball =
            io.read(ball_is_path ? cradle.ball_mesh : tetmesh_dir + cradle.ball_mesh);
        auto link = io.read(fmt::format("{}link.msh", tetmesh_dir));
        abd.apply_to(ball, cradle.stiffness * 1.0_MPa, cradle.ball_density);
        abd.apply_to(link, cradle.stiffness * 1.0_MPa, cradle.link_density);
        for(auto* mesh : {&ball, &link})
        {
            label_surface(*mesh);
            label_triangle_orient(*mesh);
        }
        ball_element.apply_to(ball);
        link_element.apply_to(link);

        auto link_obj = scene.objects().create("links");
        auto ball_obj = scene.objects().create("balls");

        // Sizes of the meshes used in wrecking_ball: a link is a loop 1.5 m
        // long along its local y, with a hole 1.1 m long; ball.msh is a loop
        // of the same size with a 2 m ball hanging 2 m below its centre.
        // Hooked pieces touch when their centres are the hole length, 1.1 m,
        // apart; farther apart, the wires would pass through each other.
        // They are placed taut, 1.5 d_hat short of touching, so the chains
        // barely drop when the balls' weight comes on. wrecking_ball's
        // 0.9 m leaves 0.2 m of slack per joint, and the balls would drop
        // and bounce on their chains at the start.
        const Float link_step = 1.1 - 1.5 * config["contact"]["d_hat"].get<Float>();
        constexpr Float ball_radius = 2.0;
        const Float     spacing     = 2 * ball_radius + cradle.ball_gap;
        const Float     length      = cradle.links * link_step + ball_radius;

        for(int i = 0; i < cradle.balls; ++i)
        {
            // A straight chain from the fixed top link, at angle theta from
            // the vertical; raised balls swing out to the left (-x).
            const Float theta =
                i < cradle.lifted ? cradle.lift_angle * std::numbers::pi / 180.0 : 0.0;
            const Vector3 pivot{(i - (cradle.balls - 1) / 2.0) * spacing, cradle.top, 0};
            const Vector3 dir{-std::sin(theta), -std::cos(theta), 0};

            // Piece k of the chain: links 0..links-1, then the ball. Every
            // other piece is turned 90 degrees about the chain, so the loops
            // interlock.
            auto place = [&](int k, const SimplicialComplex& mesh, Object& obj, bool fixed)
            {
                Transform t = Transform::Identity();
                t.translate(pivot + k * link_step * dir)
                    .rotate(AngleAxis(-theta, Vector3::UnitZ()))
                    .rotate(AngleAxis(k % 2 ? std::numbers::pi / 2 : 0.0, Vector3::UnitY()));
                SimplicialComplex m     = mesh;
                view(m.transforms())[0] = t.matrix();
                view(*m.instances().find<IndexT>(builtin::is_fixed))[0] = fixed ? 1 : 0;
                obj.geometries().create(m);
            };
            for(int k = 0; k < cradle.links; ++k)
                place(k, link, *link_obj, k == 0);
            place(cradle.links, ball, *ball_obj, false);
        }

        auto ground_obj = scene.objects().create("ground");
        ground_obj->geometries().create(
            geometry::ground(cradle.top - length - ball_radius - 1.0));
    }

    logger::info("Coefficient of friction: {}", friction);
    logger::info("Cradle: {} balls, {} raised by {} degrees, {} links per chain",
                 cradle.balls,
                 cradle.lifted,
                 cradle.lift_angle,
                 cradle.links);

    world.init(scene);
    if(!world.is_valid())
    {
        // For example, pieces placed so close that they intersect.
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
