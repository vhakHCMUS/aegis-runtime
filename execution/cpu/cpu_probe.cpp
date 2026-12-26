#include <fstream>
#include <iostream>
#include <seccomp.h>
#include <string>
#include <sys/capability.h>

int main() {
    std::ifstream cgroups("/sys/fs/cgroup/cgroup.controllers");
    std::string controllers;
    if (std::getline(cgroups, controllers)) {
        std::cout << "cgroups v2 controllers: " << controllers << '\n';
    } else {
        std::cout << "cgroups v2 controllers: unavailable\n";
    }

    scmp_filter_ctx ctx = seccomp_init(SCMP_ACT_ALLOW);
    if (!ctx) {
        std::cerr << "seccomp_init failed\n";
        return 1;
    }
    seccomp_release(ctx);
    std::cout << "libseccomp: OK\n";

    cap_t caps = cap_get_proc();
    if (!caps) {
        std::cerr << "cap_get_proc failed\n";
        return 1;
    }
    cap_free(caps);
    std::cout << "libcap: OK\n";
    return 0;
}
