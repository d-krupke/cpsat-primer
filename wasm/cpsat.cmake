# Links the browser module, created in December 2026. The Dockerfile appends an
# include of this file to the CMakeLists.txt of OR-Tools.
add_executable(cpsat ${CMAKE_CURRENT_LIST_DIR}/cpsat_wasm.cc)
target_link_libraries(cpsat PRIVATE ortools::ortools)
set_target_properties(cpsat PROPERTIES OUTPUT_NAME cpsat_core SUFFIX .mjs)
target_link_options(cpsat PRIVATE
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node
  -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=2GB -sSTACK_SIZE=8MB
  -sFILESYSTEM=0 -sDYNAMIC_EXECUTION=0 -sINCOMING_MODULE_JS_API=printErr
  -sEXPORTED_RUNTIME_METHODS=UTF8ToString,stringToNewUTF8
  -sEXPORTED_FUNCTIONS=_malloc,_free)
