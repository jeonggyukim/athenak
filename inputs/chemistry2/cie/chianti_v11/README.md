# CHIANTI v11 CIE tables per element

`ioneq_<El>.txt`: CIE ionization fractions f_q(T) from CHIANTI v11.0.2 chianti.ioneq
(Dere et al. 2009). `cool_<El>.txt`: cooling per ion per electron Lambda_q(T)
[erg cm^3 s^-1], low-density limit. 121 points, log10 T 3-9.

Copied from Tigris inputs/tables/chianti_v11 (tigris-beam-deposit faa4edb34); built by
pyathena photchem/data/build_ioneq_tables.py. Known issue: `cool_<El>` files recombination
radiation under the recombined stage (see design note p4-hot-gas.md section 6); the
higher-ion cooling inherits it, as in Tigris.
