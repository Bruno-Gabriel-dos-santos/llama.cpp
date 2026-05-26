cmake_minimum_required(VERSION 3.14)
project(llmacpp2 VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Diretórios
set(LLMACPP2_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(LLMACPP2_SRC_DIR     ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ============================================
# Biblioteca estática llmacpp2
# ============================================
add_library(llmacpp2_lib STATIC
    ${LLMACPP2_SRC_DIR}/dedup_block_map.cpp
    ${LLMACPP2_SRC_DIR}/precompute_cache.cpp
    ${LLMACPP2_SRC_DIR}/llmacpp2_context.cpp
)

target_include_directories(llmacpp2_lib PUBLIC ${LLMACPP2_INCLUDE_DIR})
target_compile_options(llmacpp2_lib PRIVATE -Wall -Wextra -O2)

# Link pthread para mutex/atomic
find_package(Threads REQUIRED)
target_link_libraries(llmacpp2_lib PUBLIC Threads::Threads)

# ============================================
# Executável demo
# ============================================
add_executable(llmacpp2_demo
    ${LLMACPP2_SRC_DIR}/llmacpp2_main.cpp
)

target_link_libraries(llmacpp2_demo PRIVATE llmacpp2_lib)
target_compile_options(llmacpp2_demo PRIVATE -Wall -Wextra -O2)

# ============================================
# Testes
# ============================================
add_executable(test_dedup tests/test_dedup.cpp)
target_link_libraries(test_dedup PRIVATE llmacpp2_lib)
target_compile_options(test_dedup PRIVATE -Wall -Wextra -O2)

add_executable(test_cache tests/test_cache.cpp)
target_link_libraries(test_cache PRIVATE llmacpp2_lib)
target_compile_options(test_cache PRIVATE -Wall -Wextra -O2)

# Análise de viabilidade Q8_0
add_executable(analise_q8
    ${LLMACPP2_SRC_DIR}/analise_q8_precompute.cpp
)
target_link_libraries(analise_q8 PRIVATE llmacpp2_lib)
target_compile_options(analise_q8 PRIVATE -Wall -Wextra -O2)

# Target para rodar todos os testes
add_custom_target(run_tests
    COMMAND test_dedup
    COMMAND test_cache
    DEPENDS test_dedup test_cache
    COMMENT "Rodando todos os testes llmacpp2..."
)

# ============================================
# Informações
# ============================================
message(STATUS "")
message(STATUS "╔══════════════════════════════════════════╗")
message(STATUS "║  LLMaCPP2 v${PROJECT_VERSION}                        ║")
message(STATUS "║  Sistema de Otimização para LLMs         ║")
message(STATUS "╠══════════════════════════════════════════╣")
message(STATUS "║  Targets:                                ║")
message(STATUS "║    llmacpp2_lib   - Biblioteca estática   ║")
message(STATUS "║    llmacpp2_demo  - Demo interativo       ║")
message(STATUS "║    test_dedup     - Testes deduplicação   ║")
message(STATUS "║    test_cache     - Testes cache          ║")
message(STATUS "║    run_tests      - Rodar todos os testes ║")
message(STATUS "╚══════════════════════════════════════════╝")
message(STATUS "")
