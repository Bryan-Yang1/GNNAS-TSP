#include "eax.hpp"
#include <stdexcept>
#include <sstream>

int main(int argc, char* argv[]) {
    try {
        if (argc != 6) throw std::runtime_error("Usage: eax instance population children depth seed");
        POPULATION = std::stoi(argv[2]);
        CHILDREN = std::stoi(argv[3]);
        DEPTH = std::stoi(argv[4]);
        unsigned long seed = std::stoul(argv[5]);
        if (POPULATION < 2 || CHILDREN < 1 || DEPTH < 1)
            throw std::runtime_error("Invalid EAX parameters");
        mt.seed(seed);
        std::ostringstream settings;
        settings << "{\"population\":" << POPULATION << ",\"children\":" << CHILDREN
                 << ",\"depth\":" << DEPTH << ",\"seed\":" << seed
                 << ",\"trials\":1,\"generation_cap\":" << GENERATION << "}";
        srs_record_configuration(settings.str());
        std::cout << "SRS_EFFECTIVE {\"population\":" << POPULATION
                  << ",\"children\":" << CHILDREN << ",\"depth\":" << DEPTH
                  << ",\"seed\":" << seed << ",\"trials\":1,\"generation_cap\":"
                  << GENERATION << "}" << std::endl;
        Tour data;
        data.input_file(argv[1]);
        std::vector<std::vector<int> > cost(data.size + 1, std::vector<int>(data.size + 1));
        std::vector<std::list<std::pair<int, int> > > nn(data.size + 1);
        data.calc_citycost_nnlist(cost, nn);
        std::vector<Individual> population(POPULATION), next_population(POPULATION);
        for (int i = 0; i < POPULATION; ++i) population[i].init(data, cost, nn);
        for (int gen = 0; gen < GENERATION; ++gen) {
            for (int i = 0; i < POPULATION; ++i)
                next_population[i] = EAX(population[i], population[(i + 1) % POPULATION], cost, nn);
            population = next_population;
            bool equal = true;
            for (int i = 1; i < POPULATION; ++i)
                if (population[i].fitness != population[0].fitness) equal = false;
            if (equal) break; // Preserve the snapshot's fitness-convergence criterion.
            std::shuffle(population.begin(), population.end(), mt);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "SRS_ERROR " << e.what() << std::endl;
        return 2;
    }
}
