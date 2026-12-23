// The browser's entry point to CP-SAT: model and parameters in, response out.
//
// Created in December 2026 for the primer's interactive examples. Everything is
// passed as the JSON form of the official protobuf messages (CpModelProto,
// SatParameters, CpSolverResponse), so JavaScript needs no protobuf library.
// Use it through cpsat.mjs, which also documents the format.

#include <emscripten.h>

#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/json/json.h"
#include "google/protobuf/message.h"
#include "ortools/sat/cp_model.pb.h"
#include "ortools/sat/cp_model_checker.h"
#include "ortools/sat/cp_model_solver.h"
#include "ortools/sat/model.h"
#include "ortools/sat/sat_parameters.pb.h"
#include "ortools/util/logging.h"

namespace sat = operations_research::sat;
namespace json = google::protobuf::json;

// Reports progress; the answer is whether to stop.
EM_JS(int, send_event, (const char* kind, const char* text), {
  return Module["onEvent"](UTF8ToString(kind), UTF8ToString(text)) ? 1 : 0;
});

namespace {

// The caller tells errors and results apart by the first character.
const char* Keep(std::string text) {
  static std::string result;  // valid until the next call
  result = std::move(text);
  return result.c_str();
}

const char* Error(absl::string_view what) {
  return Keep(absl::StrCat("!", what));
}

// Returns what is wrong with the text, or nothing.
std::string Parse(absl::string_view name, const char* text,
                  google::protobuf::Message* message) {
  const absl::Status status = json::JsonStringToMessage(text, message);
  return status.ok() ? "" : absl::StrCat(name, ": ", status.message());
}

// Responses only contain numbers and valid text, so this does not fail.
std::string ToJson(const sat::CpSolverResponse& response) {
  json::PrintOptions options;
  options.preserve_proto_field_names = true;  // as in the OR-Tools docs
  std::string text;
  const absl::Status status =
      json::MessageToJsonString(response, &text, options);
  return status.ok() ? text : absl::StrCat("!", status.message());
}

}  // namespace

// `events` names what to report: "log", "solution", and "bound".
extern "C" EMSCRIPTEN_KEEPALIVE const char* cpsat_solve(
    const char* model_json, const char* parameters_json, const char* events) {
  sat::CpModelProto model_proto;
  sat::SatParameters parameters;
  std::string error = Parse("Model", model_json, &model_proto);
  if (error.empty()) error = Parse("Parameters", parameters_json, &parameters);
  if (!error.empty()) return Error(error);
  error = sat::ValidateCpModel(model_proto);
  if (!error.empty()) return Error(absl::StrCat("Model: ", error));
  // This build has no threads, so the strategies that other builds run at the
  // same time take turns. A batch size of 1 keeps the solver from creating
  // threads for them. Two features only work with a single strategy.
  parameters.set_num_workers(1);
  parameters.set_interleave_batch_size(1);
  parameters.set_catch_sigint_signal(false);
  if (parameters.enumerate_all_solutions() ||
      !model_proto.assumptions().empty()) {
    parameters.set_interleave_search(false);
  } else if (!parameters.has_interleave_search()) {
    parameters.set_interleave_search(true);
  }
  parameters.set_log_to_stdout(false);

  sat::Model model;
  const auto send = [&model](const char* kind, const std::string& text) {
    if (send_event(kind, text.c_str())) sat::StopSearch(&model);
  };
  model.Add(sat::NewSatParameters(parameters));
  if (absl::StrContains(events, "log")) {
    model.GetOrCreate<operations_research::SolverLogger>()
        ->AddInfoLoggingCallback(
            [&send](const std::string& line) { send("log", line); });
  }
  if (absl::StrContains(events, "solution")) {
    model.Add(sat::NewFeasibleSolutionObserver(
        [&send](const sat::CpSolverResponse& response) {
          send("solution", ToJson(response));
        }));
  }
  if (absl::StrContains(events, "bound")) {
    model.Add(sat::NewBestBoundCallback(
        [&send](double bound) { send("bound", absl::StrCat(bound)); }));
  }
  return Keep(ToJson(sat::SolveCpModel(model_proto, &model)));
}

// Returns what is wrong with the model, or nothing.
extern "C" EMSCRIPTEN_KEEPALIVE const char* cpsat_validate(
    const char* model_json) {
  sat::CpModelProto model_proto;
  const std::string error = Parse("Model", model_json, &model_proto);
  if (!error.empty()) return Error(error);
  return Keep(sat::ValidateCpModel(model_proto));
}

extern "C" EMSCRIPTEN_KEEPALIVE const char* cpsat_model_stats(
    const char* model_json) {
  sat::CpModelProto model_proto;
  const std::string error = Parse("Model", model_json, &model_proto);
  if (!error.empty()) return Error(error);
  return Keep(sat::CpModelStats(model_proto));
}

// `has_objective` is empty for no.
extern "C" EMSCRIPTEN_KEEPALIVE const char* cpsat_response_stats(
    const char* response_json, const char* has_objective) {
  sat::CpSolverResponse response;
  const std::string error = Parse("Response", response_json, &response);
  if (!error.empty()) return Error(error);
  return Keep(sat::CpSolverResponseStats(response, *has_objective != '\0'));
}
