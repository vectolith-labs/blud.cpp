#include <blud/blud.hpp>
#include <iostream>
int main() {
    blud::Runtime runtime({.instance_name = "blud-quickstart"});
    if (!runtime.start()) {
        std::cerr << "Runtime is already running.\n";
        return 1;
    }
    std::cout << "BLUD runtime " << blud::version << " started: "
              << runtime.config().instance_name << '\n';
    runtime.stop();
    return 0;
}
