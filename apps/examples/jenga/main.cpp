// A Jenga tower of affine-body blocks. Some blocks are already missing, as
// in a game in progress. One more block near the bottom starts partway out,
// and a heavy striker flies in along the empty channel behind it and knocks
// it out along its length; the tower above loses its support and collapses.
//
// The tower is described in jenga.json next to this file, or in the file
// given by --tower <file>. Scene settings come from config.json or
// --config <file>, as in the other examples.

#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/affine_body_constitution.h>
#include <uipc/builtin/attribute_name.h>
#include <algorithm>
#include <fstream>
#include <numbers>
#include <set>

namespace
{
using namespace uipc;

[[noreturn]] void tower_error(const std::string& message)
{
    fmt::println(stderr, "Tower file error: {}", message);
    std::exit(1);
}

struct Tower
{
    Vector3 block_size = {0.75, 0.15, 0.25};  // length, height, width
    int     levels     = 18;
    Float   level_gap  = 0.006;  // vertical gap between levels, > d_hat
    Float   block_gap  = 0.01;   // horizontal gap between blocks in a level
    Float   density    = 600.0;  // kg/m^3
    std::set<std::pair<int, int>> missing;  // (level, slot) not built
    int                           knock_level  = 2;
    int                           knock_slot   = 1;
    Float                         knock_offset = 0.2;  // m the block sticks out
    Vector3 striker_size    = {0.5, 0.12, 0.12};       // length, height, width
    Float   striker_density = 7800.0;                  // kg/m^3, steel
    Float   striker_speed   = 15.0;                    // m/s
    Float   striker_time    = 0.25;  // s, when it reaches the block
    int     frames          = 400;
};

Tower read_tower(const std::string& path)
{
    std::ifstream ifs{path};
    if(!ifs)
        tower_error(fmt::format("cannot open {}.", path));
    Json j = Json::parse(ifs, nullptr, false, true);
    if(j.is_discarded() || !j.is_object())
        tower_error(fmt::format("{} is not a valid JSON object.", path));

    Tower t;
    try
    {
        if(j.contains("block_size"))
            for(int i = 0; i < 3; ++i)
                t.block_size[i] = j["block_size"].at(i).get<Float>();
        t.levels    = j.value("levels", t.levels);
        t.level_gap = j.value("level_gap", t.level_gap);
        t.block_gap = j.value("block_gap", t.block_gap);
        t.density   = j.value("density", t.density);
        t.frames    = j.value("frames", t.frames);
        if(j.contains("missing"))
            for(const Json& m : j["missing"])
                t.missing.insert({m.at(0).get<int>(), m.at(1).get<int>()});
        if(j.contains("pull"))
            tower_error("\"pull\" was replaced by \"knock\"; see jenga.json.");
        if(j.contains("knock"))
        {
            const Json& k  = j["knock"];
            t.knock_level  = k.value("level", t.knock_level);
            t.knock_slot   = k.value("slot", t.knock_slot);
            t.knock_offset = k.value("offset", t.knock_offset);
            if(k.contains("striker_size"))
                for(int i = 0; i < 3; ++i)
                    t.striker_size[i] = k["striker_size"].at(i).get<Float>();
            t.striker_density = k.value("striker_density", t.striker_density);
            t.striker_speed   = k.value("striker_speed", t.striker_speed);
            t.striker_time    = k.value("striker_time", t.striker_time);
        }
    }
    catch(const std::exception& e)
    {
        tower_error(fmt::format("{}: {}", path, e.what()));
    }

    if(t.levels < 1 || t.frames < 1)
        tower_error("\"levels\" and \"frames\" must be at least 1.");
    if((t.block_size.array() <= 0).any() || t.level_gap <= 0 || t.block_gap <= 0
       || t.density <= 0 || (t.striker_size.array() <= 0).any()
       || t.striker_density <= 0 || t.striker_speed <= 0 || t.striker_time <= 0)
        tower_error("sizes, gaps, densities, striker speed and time must be positive.");
    if(t.knock_offset < 0 || t.knock_offset >= t.block_size[0])
        tower_error("knock offset must be at least 0 and less than the block length.");
    if(t.striker_size[1] >= t.block_size[1] + 2 * t.level_gap)
        tower_error("the striker is too tall for the channel between levels.");
    for(auto [level, slot] : t.missing)
        if(level < 0 || level >= t.levels || slot < 0 || slot > 2)
            tower_error(fmt::format("missing block [{}, {}] is outside the tower.", level, slot));
    if(t.knock_level < 0 || t.knock_level >= t.levels || t.knock_slot < 0 || t.knock_slot > 2)
        tower_error("the knocked block is outside the tower.");
    if(t.missing.contains({t.knock_level, t.knock_slot}))
        tower_error("the knocked block is also listed as missing.");
    return t;
}
}  // namespace

int main(int argc, char** argv)
{
    using namespace uipc;
    using namespace uipc::core;
    using namespace uipc::geometry;
    using namespace uipc::constitution;

    logger::set_level(spdlog::level::info);

    auto this_output_path = AssetDir::output_path(UIPC_RELATIVE_SOURCE_FILE);
    auto this_folder      = AssetDir::folder(UIPC_RELATIVE_SOURCE_FILE);

    // Take --tower <file> out of the arguments; the rest go to the config helper.
    std::string        tower_path = fmt::format("{}jenga.json", this_folder);
    std::vector<char*> args{argv[0]};
    for(int i = 1; i < argc; ++i)
    {
        if(std::string_view{argv[i]} == "--tower")
        {
            if(i + 1 >= argc)
                tower_error("--tower needs a file path.");
            tower_path = argv[++i];
        }
        else
            args.push_back(argv[i]);
    }
    const Tower tower = read_tower(tower_path);
    logger::info("Tower file: {}", tower_path);

    Engine engine{"cuda", this_output_path};
    World  world{engine};

    auto config                             = Scene::default_config();
    config["gravity"]                       = Vector3{0, -9.8, 0};
    config["dt"]                            = 0.01;
    config["contact"]["enable"]             = true;
    config["contact"]["friction"]["enable"] = true;
    config["contact"]["d_hat"]              = 0.005;
    config["line_search"]["max_iter"]       = 8;
    config["integrator"]["type"] = "bdf1";  // "bdf1", "bdf2", "newmark" or "sdirk2"
    // Settings in config.json next to this file, or in --config <file>,
    // override the ones above without recompiling.
    // Coefficient of friction of every contact; config.json may set "friction".
    Float friction = 0.4;
    test::Scene::apply_config_file(
        config, this_folder, static_cast<int>(args.size()), args.data(), &friction);
    test::Scene::dump_config(config, this_output_path);

    // Levels that start closer than d_hat start inside the contact barrier,
    // which pushes them apart hard enough to throw the top blocks.
    if(tower.level_gap <= config["contact"]["d_hat"].get<Float>())
        logger::warn(
            "level_gap {} is not above d_hat; the levels start inside "
            "the contact distance and will be pushed apart.",
            tower.level_gap);

    Scene scene{config};
    {
        AffineBodyConstitution abd;
        scene.contact_tabular().default_model(friction, 20.0_GPa);
        auto default_element = scene.contact_tabular().default_element();

        // A unit cube scaled to one block, with its length along x.
        const Float L   = tower.block_size[0];
        const Float H   = tower.block_size[1];
        const Float W   = tower.block_size[2];
        Transform   pre = Transform::Identity();
        pre.scale(Vector3{L, H, W});
        SimplicialComplexIO io{pre};
        auto block = io.read(fmt::format("{}cube.msh", AssetDir::tetmesh_path()));
        label_surface(block);
        label_triangle_orient(block);
        abd.apply_to(block, 100.0_MPa, tower.density);
        default_element.apply_to(block);

        auto blocks  = scene.objects().create("blocks");
        auto knocked = scene.objects().create("knocked_block");
        // Direction the knocked block slides out: along its length.
        const Vector3 axis =
            tower.knock_level % 2 == 0 ? Vector3::UnitX() : Vector3::UnitZ();

        // Even levels run along x, odd levels along z; slot 1 is the middle.
        auto block_transform = [&](int level, int slot) -> Transform
        {
            const Float y = tower.level_gap + H / 2 + level * (H + tower.level_gap);
            const Float offset = (slot - 1) * (W + tower.block_gap);
            Transform   t      = Transform::Identity();
            if(level % 2 == 0)
                t.translate(Vector3{0, y, offset});
            else
                t.translate(Vector3{offset, y, 0})
                    .rotate(AngleAxis(std::numbers::pi / 2, Vector3::UnitY()));
            return t;
        };

        for(int level = 0; level < tower.levels; ++level)
            for(int slot = 0; slot < 3; ++slot)
            {
                if(tower.missing.contains({level, slot}))
                    continue;
                SimplicialComplex mesh = block;
                Transform         t    = block_transform(level, slot);
                if(level == tower.knock_level && slot == tower.knock_slot)
                {
                    // Already partway out, marking the block to be knocked out.
                    t.pretranslate(axis * tower.knock_offset);
                    view(mesh.transforms())[0] = t.matrix();
                    knocked->geometries().create(mesh);
                }
                else
                {
                    view(mesh.transforms())[0] = t.matrix();
                    blocks->geometries().create(mesh);
                }
            }

        // The striker is thrown at the knocked block's back end, through the
        // channel the block slides along. It flies on an arc that peaks as it
        // reaches the block, so it moves level inside the channel: it starts
        // g T^2 / 2 lower with upward speed g T, where T is striker_time.
        // A fast knock takes the block out before friction drags the tower
        // above along with it.
        const Float g = -scene.config().find<Vector3>("gravity")->view()[0].y();
        const Float T = tower.striker_time;
        const Float ls = tower.striker_size[0];
        const Float hs = tower.striker_size[1];
        const Transform knock_at = block_transform(tower.knock_level, tower.knock_slot);
        const Vector3 back_end =
            knock_at.translation() + axis * (tower.knock_offset - L / 2);
        Vector3 start_pos = back_end - axis * (ls / 2 + tower.striker_speed * T);
        start_pos.y() -= g * T * T / 2;
        if(start_pos.y() - hs / 2 <= 0)
            tower_error(
                "the striker would start below the ground; "
                "shorten striker_time.");

        Transform striker_pre = Transform::Identity();
        striker_pre.scale(tower.knock_level % 2 == 0 ?
                              Vector3{ls, hs, tower.striker_size[2]} :
                              Vector3{tower.striker_size[2], hs, ls});
        SimplicialComplexIO striker_io{striker_pre};
        auto                striker =
            striker_io.read(fmt::format("{}cube.msh", AssetDir::tetmesh_path()));
        label_surface(striker);
        label_triangle_orient(striker);
        abd.apply_to(striker, 100.0_MPa, tower.striker_density);
        default_element.apply_to(striker);
        Transform striker_t = Transform::Identity();
        striker_t.translate(start_pos);
        view(striker.transforms())[0] = striker_t.matrix();
        // An affine body's velocity is the time derivative of its transform:
        // the translation column is the linear velocity.
        Matrix4x4 velocity = Matrix4x4::Zero();
        velocity.block<3, 1>(0, 3) = axis * tower.striker_speed + Vector3{0, g * T, 0};
        auto velocity_attr = striker.instances().find<Matrix4x4>(builtin::velocity);
        if(!velocity_attr)
            velocity_attr = striker.instances().create<Matrix4x4>(builtin::velocity,
                                                                  Matrix4x4::Zero());
        view(*velocity_attr)[0] = velocity;
        scene.objects().create("striker")->geometries().create(striker);

        auto ground_obj = scene.objects().create("ground");
        ground_obj->geometries().create(geometry::ground(0.0));
    }

    logger::info("Coefficient of friction: {}", friction);
    logger::info("Tower: {} levels, {} blocks missing, knocking level {} slot {} at {} s",
                 tower.levels,
                 tower.missing.size(),
                 tower.knock_level,
                 tower.knock_slot,
                 tower.striker_time);

    world.init(scene);
    SceneIO sio{scene};
    sio.write_surface(fmt::format("{}scene_surface{}.obj", this_output_path, 0));
    EnergyRecorder energy{world, scene, fmt::format("{}energy.csv", this_output_path)};
    energy.record();  // initial state

    while(world.frame() < static_cast<SizeT>(tower.frames))
    {
        world.advance();
        world.retrieve();
        sio.write_surface(
            fmt::format("{}scene_surface{}.obj", this_output_path, world.frame()));
        energy.record();
        fmt::println("frame: {}", world.frame());
    }
}
