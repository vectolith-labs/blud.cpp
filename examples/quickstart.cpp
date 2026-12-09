#include <blud/blud.hpp>
#include <iostream>
int main() {
    blud::Runtime runtime({.instance_name = "blud-quickstart"});
    if (!runtime.start()) return 1;
    std::cout << "BLUD native runtime " << blud::version << " started: "
              << runtime.config().instance_name << '\n';
    runtime.stop();
    return 0;
}
