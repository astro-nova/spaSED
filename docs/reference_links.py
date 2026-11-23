"""Paper links for the documentation.

Every entry becomes a named hyperlink target on every page (``rst_epilog`` in
``conf.py``), so a page cites a paper as ```Calzetti et al. (2000)`_``, and
```Calzetti et al. 2000 <Calzetti et al. (2000)_>`_`` inside parentheses.
Links go to the DOI, or to ADS where the paper has none.
"""

REFERENCES = {
    "Alsing et al. (2020)": "https://doi.org/10.3847/1538-4365/ab917f",
    "Baldwin (1977)": "https://doi.org/10.1086/155294",
    "Behroozi et al. (2013)": "https://doi.org/10.1088/0004-637x/770/1/57",
    "Bell et al. (2003)": "https://doi.org/10.1086/378847",
    "Boroson & Green (1992)": "https://doi.org/10.1086/191661",
    "Byler et al. (2017)": "https://doi.org/10.3847/1538-4357/aa6c66",
    "Calzetti et al. (2000)": "https://doi.org/10.1086/308692",
    "Cardelli et al. (1989)": "https://doi.org/10.1086/167900",
    "Carnall et al. (2018)": "https://doi.org/10.1093/mnras/sty2169",
    "Carnall et al. (2019)": "https://doi.org/10.3847/1538-4357/ab04a2",
    "Casey (2012)": "https://doi.org/10.1111/j.1365-2966.2012.21455.x",
    "Chabrier (2003)": "https://doi.org/10.1086/376392",
    "Charlot & Fall (2000)": "https://doi.org/10.1086/309250",
    "Choi et al. (2016)": "https://doi.org/10.3847/0004-637x/823/2/102",
    "Conroy & Gunn (2010)": "https://doi.org/10.1088/0004-637x/712/2/833",
    "Conroy et al. (2009)": "https://doi.org/10.1088/0004-637x/699/1/486",
    "da Cunha et al. (2008)": "https://doi.org/10.1111/j.1365-2966.2008.13535.x",
    "Diemer et al. (2017)": "https://doi.org/10.3847/1538-4357/aa68e5",
    "Dietrich et al. (2002)": "https://ui.adsabs.harvard.edu/abs/2002ApJ...564..581D",
    "Draine & Li (2007)": "https://doi.org/10.1086/511055",
    "Ferland et al. (2013)": "https://ui.adsabs.harvard.edu/abs/2013RMxAA..49..137F",
    "Fitzpatrick & Massa (1990)": "https://doi.org/10.1086/191413",
    "Fitzpatrick (1999)": "https://doi.org/10.1086/316293",
    "Gladders et al. (2013)": "https://doi.org/10.1088/0004-637x/770/1/64",
    "Gordon et al. (2003)": "https://doi.org/10.1086/376774",
    "Grandi (1982)": "https://doi.org/10.1086/159799",
    "Inoue et al. (2014)": "https://doi.org/10.1093/mnras/stu936",
    "Johnson et al. (2021)": "https://doi.org/10.3847/1538-4365/abef67",
    "Kennicutt (1998)": "https://doi.org/10.1146/annurev.astro.36.1.189",
    "Kriek & Conroy (2013)": "https://doi.org/10.1088/2041-8205/775/1/l16",
    "Leja et al. (2017)": "https://doi.org/10.3847/1538-4357/aa5ffe",
    "Leja et al. (2018)": "https://doi.org/10.3847/1538-4357/aaa8db",
    "Leja et al. (2019)": "https://doi.org/10.3847/1538-4357/ab133c",
    "Lower et al. (2022)": "https://doi.org/10.3847/1538-4357/ac6959",
    "Madau (1995)": "https://doi.org/10.1086/175332",
    "Nenkova et al. (2008a)": "https://doi.org/10.1086/590482",
    "Nenkova et al. (2008b)": "https://doi.org/10.1086/590483",
    "Noll et al. (2009)": "https://doi.org/10.1051/0004-6361/200912497",
    "O'Donnell (1994)": "https://doi.org/10.1086/173713",
    "Reddy et al. (2015)": "https://doi.org/10.1088/0004-637x/806/2/259",
    "Richardson et al. (2014)": "https://doi.org/10.1093/mnras/stt2056",
    "Salim et al. (2018)": "https://doi.org/10.3847/1538-4357/aabf3c",
    "Salim & Narayanan (2020)": "https://doi.org/10.1146/annurev-astro-032620-021933",
    "Shakura & Sunyaev (1973)": "https://ui.adsabs.harvard.edu/abs/1973A%26A....24..337S",
    "Stalevski et al. (2012)": "https://doi.org/10.1111/j.1365-2966.2011.19775.x",
    "Stalevski et al. (2016)": "https://doi.org/10.1093/mnras/stw444",
    "Stepney et al. (2024)": "https://arxiv.org/abs/2408.10403",
    "Temple et al. (2021)": "https://doi.org/10.1093/mnras/stab2586",
    "Vanden Berk et al. (2001)": "https://doi.org/10.1086/321167",
    "Wang et al. (2025)": "https://doi.org/10.3847/1538-4357/adc1ca",
}


def rst_targets():
    """The targets as reStructuredText, for ``rst_epilog``."""
    return "\n".join(f".. _{label}: {url}" for label, url in REFERENCES.items())
