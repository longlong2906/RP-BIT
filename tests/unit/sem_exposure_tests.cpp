// The exact (rational) exposure integral that reports
// every path and checks the fast integral of RP-BIT*.
#include "terrain25d/SemExposure.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace terrain25d;
namespace {

void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

void near(double a, double b) {
    check(std::isfinite(a) && std::isfinite(b) &&
              std::abs(a - b) <= 1e-8 + 1e-8 * std::max(std::abs(a), std::abs(b)),
          "SEM exposure analytic value differs");
}

Terrain terrain(double slope = 0., bool missing = false) {
    std::vector<double> heights;
    for (unsigned j = 0; j <= 10; ++j)
        for (unsigned i = 0; i <= 10; ++i)
            heights.push_back(slope * i);

    if (missing)
        heights[5 * 11 + 5] = std::numeric_limits<double>::quiet_NaN();
    return Terrain(11, 11, 0, 0, 1, 1, heights, std::vector<int>(100), {}, .1, 0, 35);
}

std::shared_ptr<const SafetyField> field(std::vector<double> risks = std::vector<double>(100, 20.),
                                         std::vector<int> support = std::vector<int>(100, 1)) {
    return std::make_shared<const SafetyField>(10, 10, 0, 0, 1, 10, 10, std::move(support),
                                               std::move(risks));
}

void analyticIntegral() {
    const auto map = terrain(.25);
    const auto risks = field();
    const Point start{1.5, 1.5}, goal{8.5, 7.5}, middle{5, 4.5};
    const double length = std::sqrt(49. + 36. + 1.75 * 1.75);
    near(*semExposureCanonical(map, *risks, start, goal), 20. * length);
    near(*semExposureCanonical(map, *risks, goal, start), 20. * length);
    near(*semExposureCanonical(map, *risks, start, middle) +
             *semExposureCanonical(map, *risks, middle, goal),
         20. * length);
    near(*semExposureCanonical(map, *risks, start, start), 0.);
}

void boundaryAndInvalidSemantics() {
    const auto map = terrain();
    auto values = std::vector<double>(100, 2.);
    for (int i = 0; i < 10; ++i)
        values[5 * 10 + i] = 8.;
    const auto risks = field(values);
    const Point a{1.5, 5.}, b{8.5, 5.}, m{4.25, 5.};
    near(*semExposureCanonical(map, *risks, a, b), 56.);
    near(*semExposureCanonical(map, *risks, b, a), 56.);
    near(*semExposureCanonical(map, *risks, a, m) + *semExposureCanonical(map, *risks, m, b), 56.);
    near(*semExposureCanonical(map, *risks, {5., 5.}, {5., 5.}), 0.);

    // An isolated high-risk corner contributes zero length but remains a hard safety contact.
    auto cornerValues = std::vector<double>(100, 0.);
    cornerValues[4 * 10 + 5] = 41.;
    const auto corner = field(cornerValues);
    near(*semExposureCanonical(map, *corner, {4.5, 4.5}, {5.5, 5.5}), 0.);
    const SafetyPolicy cornerPolicy(map, corner, 40, 35);
    check(!cornerPolicy.validMotion({4.5, 4.5}, {5.5, 5.5}),
          "isolated risk41 contact bypassed hard safety");

    auto support = std::vector<int>(100, 1);
    support[5 * 10 + 4] = 0;
    values[5 * 10 + 4] = 0.;
    const auto unsupported = field(values, support);
    check(!semExposureCanonical(map, *unsupported, a, b),
          "missing SEM support was assigned zero risk");
    check(!semExposureCanonical(map, *unsupported, {4.5, 5.5}, {4.5, 5.5}),
          "zero edge fabricated support");
    check(!semExposureCanonical(terrain(0., true), *risks, {2.5, 5.5}, {7.5, 5.5}),
          "NoData exposure fabricated");
    check(!semExposureCanonical(map, *risks, {-1., 5.}, {8., 5.}), "outside exposure fabricated");
}

void exactRasterBoundaryRegression() {
    const auto map = terrain();
    auto values = std::vector<double>(100, 2.);
    for (int i = 0; i < 10; ++i)
        values[5 * 10 + i] = 8.;

    const auto risks = field(values);
    const double ulp = std::nextafter(5., INFINITY) - 5.;
    for (const double rightX : {1.75, 8.75}) {
        const Point a{1.25, 5. - 8. * ulp}, b{rightX, 5. - 32. * ulp};
        const Point middle{(a.x + b.x) / 2., 5. - 20. * ulp};
        const auto whole = semExposureCanonical(map, *risks, a, b),
                   reverse = semExposureCanonical(map, *risks, b, a);
        const auto first = semExposureCanonical(map, *risks, a, middle),
                   second = semExposureCanonical(map, *risks, middle, b);
        check(whole && reverse && first && second, "exact near-boundary integral unavailable");

        const double expected = 2. * std::hypot(b.x - a.x, b.y - a.y);
        near(*whole, expected);
        near(*reverse, expected);
        near(*first + *second, expected);
    }

    const Point start{1.25, 5.}, end{1.75, std::nextafter(5., -INFINITY)};
    check((start.y + end.y) / 2. == 5., "one-ULP fixture does not round midpoint onto boundary");
    const auto sliver = semExposureCanonical(map, *risks, start, end),
               reverse = semExposureCanonical(map, *risks, end, start);
    check(sliver && reverse, "one-ULP slanted edge unavailable");

    near(*sliver, 1.);
    near(*reverse, 1.);

    // Exact positive-length boundary contact still takes the incident maximum.
    near(*semExposureCanonical(map, *risks, {1.25, 5.}, {1.75, 5.}), 4.);
}

void roundedSurfaceEndpointRegression() {
    // The lifted polyline's arithmetic endpoint of these two edges is one ULP below or above
    // the requested endpoint. A complete analytic plane isolates cut reconstruction from safety.
    std::vector<double> heights;
    for (int j = 0; j <= 40; ++j)
        for (int i = 0; i <= 40; ++i)
            heights.push_back(.25 * i);

    const Terrain map(41, 41, 0, 0, 1, 1, std::move(heights), std::vector<int>(1600), {}, .1, 0,
                      35);
    const SafetyField risks(40, 40, 0, 0, 1, 40, 40, std::vector<int>(1600, 1),
                            std::vector<double>(1600, 20.));

    const std::pair<Point, Point> edges[] = {
        {{4.413526356695283, 22.16450639193167}, {13.547450037716247, 29.0779241759954}},
        {{4.0777092708496765, 20.550916129387453}, {15.092693098563915, 14.069778126006993}},
    };

    for (const auto &[a, b] : edges) {
        const auto forward = semExposureCanonical(map, risks, a, b);
        const auto backward = semExposureCanonical(map, risks, b, a);
        check(forward && backward,
              "rounded surface endpoint made supported SEM exposure undefined");

        const double expected = 20. * std::hypot(b.x - a.x, b.y - a.y, .25 * (b.x - a.x));
        near(*forward, expected);
        near(*backward, expected);
    }
}

}  // namespace

int main() {
    try {
        analyticIntegral();
        boundaryAndInvalidSemantics();
        exactRasterBoundaryRegression();
        roundedSurfaceEndpointRegression();
        std::cout << "PASS exact SEM exposure integral: analytic values, raster boundaries, "
                     "missing support, rounded endpoints\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
