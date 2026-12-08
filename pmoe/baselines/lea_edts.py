def search(trial, model=None):


    while True:
        original=int(trial.policy_rng.choice([0,1,2,3]))
        latent=int(trial.policy_rng.choice([0,1,2,3]))
        trial.step((.5,original,latent),dual=True)
