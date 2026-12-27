if __name__ == '__main__':
    from splus_chain_probe import evolve,Path
    for seed in (11,23,37):
        evolve('mixed',Path('runs/splus-sparse-probe-20261220'),seed=seed,sparse=True)
