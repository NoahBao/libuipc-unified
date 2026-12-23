#pragma once
#include <app/require_log.h>
#include <uipc/common/json.h>
namespace uipc::test
{
class Unused
{
};
constexpr Unused unused;

template <typename T>
void operator+(Unused, T&&) noexcept
{
}

class Scene
{
  public:
    static Json default_config();
    static void dump_config(const Json& config, std::string_view workspace);

    // Apply an optional JSON file on top of config as a merge patch (RFC 7386):
    // the keys in the file replace those in config, and keys it leaves out
    // keep their values. The file is the one given by --config <file> on the
    // command line, or else config.json in folder if it exists. Exits with an
    // error message if the file cannot be read or the result is not a valid
    // scene config.
    //
    // If friction is given, the file may also set "friction" at its top
    // level: the coefficient of friction the example passes to its contact
    // model. It is not a scene config key, so it is taken out of the file
    // before the merge.
    static void apply_config_file(Json&            config,
                                  std::string_view folder,
                                  int              argc,
                                  char**           argv,
                                  double*          friction = nullptr);
};


}  // namespace uipc::test

#define UNUSED ::uipc::test::unused +
