set(TARGET llama-solos-verify)
add_executable(${TARGET} solos-verify.cpp solos-verify-ref.cpp solos-check.cpp solos-check.h)
target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
