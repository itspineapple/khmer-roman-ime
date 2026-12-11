find_package(Fcitx5Core REQUIRED)

add_library(khmerroman MODULE khmerroman.cpp)
target_link_libraries(khmerroman PRIVATE Fcitx5::Core khmer_core)
target_compile_definitions(khmerroman PRIVATE KHMER_MODEL_DIR="${KHMER_MODEL_INSTALL_DIR}")
set_target_properties(khmerroman PROPERTIES PREFIX "lib" CXX_STANDARD 20) # fcitx5 headers need C++20

install(TARGETS khmerroman DESTINATION "${FCITX_INSTALL_ADDONDIR}")
install(FILES khmerroman-addon.conf RENAME khmerroman.conf DESTINATION "${FCITX_INSTALL_PKGDATADIR}/addon")
install(FILES khmerroman-im.conf RENAME khmerroman.conf DESTINATION "${FCITX_INSTALL_PKGDATADIR}/inputmethod")
