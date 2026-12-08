# CHIANTI v11 CIE tables per element

`ioneq_<El>.txt`: CIE ionization fractions f_q(T) from CHIANTI v11.0.2 chianti.ioneq
(Dere et al. 2009). `cool_<El>.txt`: cooling per ion per electron Lambda_q(T)
[erg cm^3 s^-1], low-density limit. 121 points, log10 T 3-9.

Copied from Tigris inputs/tables/chianti_v11 (tigris-beam-deposit faa4edb34); built by
pyathena photchem/data/build_ioneq_tables.py.

`cool_<El>.txt` is the total: bound-bound, two-photon, free-free and free-bound, with
free-bound of X^(q+1) + e -> X^q filed under the recombined stage q (the file header,
"bound-bound", is stale). `cool_FB_<El>.txt` is that free-bound part alone, same layout
(header also says "bound-bound"; copied from pyathena data/microphysics/chianti_v11,
built by pyathena/chemistry/tables/chianti_v11/build_cool.py). `CIEElement::Cooling`
moves free-bound to the recombining stage q + 1; `Stages` and `HighCooling` (tracked-ion
higher-ion cooling) still use the unshifted totals.

Data gaps: CHIANTI v11.0.2 has no level or collision data for Ca III and Ca IV
(continuum only), and Ca V-VI line cooling is 10-60 times below Gnat & Ferland (2012);
Ca CIE cooling is low at 1e5-10^5.5 K (under 1% of the total).
