"""Reproduce the locked pilot and documented substitution without editing the protocol."""
from v8_inputs import OUT,save
import v8_challenge
import v8_extra

def hd_trials():
    try:
        v8_challenge.main()
    except ValueError as e:
        if str(e)!='Insufficient reference points at 22' or not all((OUT/f'D{i}.json').exists() for i in range(5)):
            raise
        print('Excluded E as in original run:',e)
        save(OUT/'excluded.json',dict(name='E',reason=str(e)))
    v8_extra.main()
if __name__=='__main__':hd_trials()
