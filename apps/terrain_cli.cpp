#include "terrain25d/Terrain.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--version") {
            std::cout << "terrain25d 0.1.0; state=xy; diagonal=SW_NE; objective=surface_length\n";
            return 0;
        }
        if (argc < 2)
            throw std::runtime_error(
                "usage: terrain_cli MAP.t25d [--collision-index] [--scalar-cost] "
                "< edges.txt (ax ay bx by per line)");

        bool indexed = false, scalar = false;
        for (int k = 2; k < argc; ++k) {
            const std::string option = argv[k];
            if (option == "--collision-index")
                indexed = true;
            else if (option == "--scalar-cost")
                scalar = true;
            else
                throw std::runtime_error("unknown option: " + option);
        }

        auto map = terrain25d::Terrain::load(argv[1]);
        if (indexed)
            map.enableCollisionIndex();
        std::cout << std::setprecision(17);

        terrain25d::Point a{}, b{};
        while (std::cin >> a.x >> a.y >> b.x >> b.y) {
            auto surf = map.surfaceEdge(a, b);
            terrain25d::EdgeEvaluation e;
            if (scalar) {
                const bool clear = map.validMotion(a, b);
                const double cost = map.surfaceCost(a, b);
                e = {clear && std::isfinite(cost), cost,
                     surf.points.empty() ? 0 : surf.points.size() - 1,
                     !std::isfinite(cost) ? surf.reason
                     : clear              ? "ok"
                                          : "forbidden_capsule"};
            } else {
                e = map.evaluate(a, b);
            }

            std::cout << "{\"valid\":" << (e.valid ? "true" : "false") << ",\"cost\":";
            if (std::isfinite(e.cost))
                std::cout << e.cost;
            else
                std::cout << "null";

            std::cout << ",\"faces\":" << e.faces << ",\"reason\":\"" << e.reason
                      << "\",\"surface\":[";

            bool first = true;
            for (auto p : surf.points) {
                if (!first)
                    std::cout << ',';
                first = false;
                std::cout << '[' << p.x << ',' << p.y << ',' << p.z << ']';
            }

            std::cout << "],\"collision_index_enabled\":"
                      << (map.collisionIndexEnabled() ? "true" : "false")
                      << ",\"scalar_cost\":" << (scalar ? "true" : "false") << "}\n";
        }

        if (!std::cin.eof())
            throw std::runtime_error("invalid edge input");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
