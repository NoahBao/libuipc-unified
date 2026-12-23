#include <app/test_utils.h>
#include <uipc/core/scene.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <fmt/format.h>

namespace uipc::test
{
Json Scene::default_config()
{
    Json config = uipc::core::Scene::default_config();
    config["extras"]["strict_mode"]["enable"] = true;
    config["newton"]["max_iter"]              = 1024;
    return config;
}

void Scene::dump_config(const Json& config, std::string_view workspace)
{
    auto          filename = fmt::format("{}config.json", workspace);
    std::ofstream ofs(filename);
    ofs << config.dump(4);
    logger::info("Scene Config dumped to {}", filename);
}

[[noreturn]] static void config_file_error(std::string_view msg)
{
    logger::error("{}", msg);
    std::exit(1);
}

void Scene::apply_config_file(Json& config, std::string_view folder, int argc, char** argv, double* friction)
{
    namespace fs = std::filesystem;

    fs::path path;
    bool     named = false;
    for(int i = 1; i < argc; ++i)
    {
        std::string_view arg{argv[i]};
        if(arg != "--config")
            config_file_error(fmt::format("Unknown argument '{}'. The only option is --config <file>.",
                                          arg));
        if(i + 1 >= argc)
            config_file_error("--config needs a file path.");
        path  = argv[++i];
        named = true;
    }

    if(!named)
    {
        path = fs::path{std::string{folder}} / "config.json";
        if(!fs::exists(path))
        {
            logger::info("No config file at {}; using the settings in main.cpp.",
                         path.string());
            return;
        }
    }

    std::ifstream ifs{path};
    if(!ifs)
        config_file_error(fmt::format("Cannot open config file {}.", path.string()));

    // Allow // and /* */ comments in the file.
    Json patch = Json::parse(ifs, nullptr, false, true);
    if(patch.is_discarded() || !patch.is_object())
        config_file_error(fmt::format("Config file {} is not a valid JSON object.",
                                      path.string()));

    // "friction" belongs to the example, not to the scene config.
    if(patch.contains("friction"))
    {
        if(!friction)
            config_file_error(fmt::format("Config file {} sets \"friction\", which this example does not read.",
                                          path.string()));
        const Json& mu = patch["friction"];
        if(!mu.is_number() || !std::isfinite(mu.get<double>()) || mu.get<double>() < 0.0)
            config_file_error(fmt::format("Config file {}: \"friction\" must be a number >= 0, not {}.",
                                          path.string(),
                                          mu.dump()));
        *friction = mu.get<double>();
        patch.erase("friction");
    }

    config.merge_patch(patch);

    // Building a scene checks every key and value against the config schema.
    try
    {
        uipc::core::Scene check{config};
    }
    catch(const std::exception& e)
    {
        config_file_error(fmt::format("Config file {} gives an invalid scene config: {}",
                                      path.string(),
                                      e.what()));
    }

    logger::info("Applied config file {}:\n{}", path.string(), patch.dump(4));
    if(friction)
        logger::info("Coefficient of friction: {}", *friction);
}
}  // namespace uipc::test
