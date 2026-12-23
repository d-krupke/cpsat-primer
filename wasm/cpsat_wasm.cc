// The browser's entry point to CP-SAT: model and parameters in, response out.
//
// Created in December 2026 for the primer's interactive examples. Everything is
// passed as the JSON form of the official protobuf messages (CpModelProto,
// SatParameters, CpSolverResponse), so JavaScript needs no protobuf library.
// Use it through cpsat.mjs, which also documents the format.

#include <emscripten.h>

#include <string>
#include <utility>

#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/json/json.h"
#include "ortools/sat/cp_model.pb.h"
#include "ortools/sat/cp_model_checker.h"
#include "ortools/sat/cp_model_solver.h"
#include "ortools/sat/model.h"
#include "ortools/sat/sat_parameters.pb.h"
#include "ortools/util/logging.h"

namespace sat = operations_research::sat;
namespace json = google::protobuf::json;

EM_JS(void, forward_log, (const char* line), {
  if (Module["onLog"]) Module["onLog"](UTF8ToString(line));
});

namespace {

// The caller tells errors and responses apart by the first character.
const char* Keep(std::string text) {
  static std::string result;  // valid until the next call
  result = std::move(text);
  return result.c_str();
}

const char* Error(absl::string_view what) {
  return Keep(absl::StrCat("!", what));
}

}  // namespace

extern "C" EMSCRIPTEN_KEEPALIVE const char* cpsat_solve(
    const char* model_json, const char* parameters_json) {
  sat::CpModelProto model_proto;
  if (auto status = json::JsonStringToMessage(model_json, &model_proto);
      !status.ok()) {
    return Error(absl::StrCat("Model: ", status.message()));
  }
  sat::SatParameters parameters;
  if (auto status = json::JsonStringToMessage(parameters_json, &parameters);
      !status.ok()) {
    return Error(absl::StrCat("Parameters: ", status.message()));
  }
  if (std::string error = sat::ValidateCpModel(model_proto); !error.empty()) {
    return Error(absl::StrCat("Model: ", error));
  }
  parameters.set_num_workers(1);  // this build has no threads
  parameters.set_log_to_stdout(false);

  sat::Model model;
  model.Add(sat::NewSatParameters(parameters));
  model.GetOrCreate<operations_research::SolverLogger>()
      ->AddInfoLoggingCallback(
          [](const std::string& line) { forward_log(line.c_str()); });
  const sat::CpSolverResponse response = sat::SolveCpModel(model_proto, &model);

  json::PrintOptions options;
  options.preserve_proto_field_names = true;  // as in the OR-Tools docs
  std::string text;
  if (auto status = json::MessageToJsonString(response, &text, options);
      !status.ok()) {
    return Error(status.message());
  }
  return Keep(std::move(text));
}
