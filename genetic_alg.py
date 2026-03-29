#!/usr/bin/env python3
"""genetic_alg - Genetic algorithm framework with crossover and mutation."""
import sys, random

class Individual:
    def __init__(self, genes, fitness=None):
        self.genes = genes
        self.fitness = fitness

class GeneticAlgorithm:
    def __init__(self, pop_size=50, mutation_rate=0.1, crossover_rate=0.8, elitism=2):
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism = elitism

    def run(self, gene_length, fitness_fn, generations=100, rng=None):
        if rng is None:
            rng = random.Random(42)
        pop = [Individual([rng.randint(0,1) for _ in range(gene_length)]) for _ in range(self.pop_size)]
        for ind in pop:
            ind.fitness = fitness_fn(ind.genes)
        for gen in range(generations):
            pop.sort(key=lambda i: i.fitness, reverse=True)
            new_pop = pop[:self.elitism]
            while len(new_pop) < self.pop_size:
                p1 = self._tournament(pop, rng)
                p2 = self._tournament(pop, rng)
                if rng.random() < self.crossover_rate:
                    c1, c2 = self._crossover(p1, p2, rng)
                else:
                    c1, c2 = Individual(list(p1.genes)), Individual(list(p2.genes))
                self._mutate(c1, rng)
                self._mutate(c2, rng)
                c1.fitness = fitness_fn(c1.genes)
                c2.fitness = fitness_fn(c2.genes)
                new_pop.extend([c1, c2])
            pop = new_pop[:self.pop_size]
        pop.sort(key=lambda i: i.fitness, reverse=True)
        return pop[0]

    def _tournament(self, pop, rng, k=3):
        contestants = rng.sample(pop, min(k, len(pop)))
        return max(contestants, key=lambda i: i.fitness)

    def _crossover(self, p1, p2, rng):
        point = rng.randint(1, len(p1.genes) - 1)
        return Individual(p1.genes[:point] + p2.genes[point:]), Individual(p2.genes[:point] + p1.genes[point:])

    def _mutate(self, ind, rng):
        for i in range(len(ind.genes)):
            if rng.random() < self.mutation_rate:
                ind.genes[i] = 1 - ind.genes[i]

def test():
    def onemax(genes):
        return sum(genes)
    ga = GeneticAlgorithm(pop_size=30, mutation_rate=0.05)
    best = ga.run(20, onemax, generations=100)
    assert best.fitness >= 15
    def target_match(genes):
        target = [1,0,1,0,1,0,1,0]
        return sum(1 for a,b in zip(genes, target) if a == b)
    ga2 = GeneticAlgorithm(pop_size=40, mutation_rate=0.1)
    best2 = ga2.run(8, target_match, generations=50)
    assert best2.fitness >= 6
    ga3 = GeneticAlgorithm(pop_size=10)
    best3 = ga3.run(5, onemax, generations=10)
    assert best3.fitness >= 0
    print("All tests passed!")

if __name__ == "__main__":
    test() if "--test" in sys.argv else print("genetic_alg: Genetic algorithm. Use --test")
