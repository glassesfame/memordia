import sys
import matplotlib
import numpy as np
import pandas as pd
import astropy.constants as a
import matplotlib.pyplot as plt

from pathlib import Path
currdir = str((Path(__file__).resolve()).parent)
homedir = str(Path(currdir).parent.absolute())
datadir = lambda file: f'{currdir}/data/{file}'
# sys.path.insert(0, f'{homedir}/helpers')
# import utilsD2 as u

SKIPROW = 291
EXOARCHFILE = 'PS_2025.09.19_02.12.09.csv'
TRUNCCOLTXT = 'trunccolumns.txt'
DISCM = ['Radial Velocity', 'Transit', 'Transit Timing Variations']
QUICKCOLS = ['pl_name', 'hostname', 'discoverymethod', 'sy_pnum', \
             'pl_orbper', 'pl_rade', 'pl_radj', 'pl_ratror', \
             'pl_masse', 'pl_massj', 'pl_msinie', 'pl_msinij']

def fixcolformat(arr):
    '''
    Example row: # COLUMN pl_name:        Planet Name
    Therefore, our delimiter is '#' and then we treat the elements
    accordingly to extract the column name.
    '''
    rmedcol = arr[-1].strip(' COLUMN ')
    return rmedcol.split(':')[0]

def getExoCols(file):
    '''
    Load in either columninfo.txt or trunccolumns.txt
    '''
    txt = np.loadtxt(datadir(file), comments='+++', delimiter='#', dtype=object)
    return np.array([fixcolformat(row) for row in txt], dtype=object)

def getDefaultCat(cols=TRUNCCOLTXT, path=datadir(EXOARCHFILE), savefile=''):
    '''
    cols can be a file name, which will allow us to read the columns
    from the txt file or it can be a list.
    '''
    if isinstance(cols, str):
        cols = getExoCols(cols)
    exoarch = pd.read_csv(path, skiprows=SKIPROW)
    allcat = exoarch.loc[exoarch.sy_pnum > 1, cols]
    cat = (allcat[allcat.default_flag == 1]).drop('default_flag', axis=1)

    if savefile != '':
        cat.to_csv(datadir(f'{savefile}.csv'), index=False)
    
    return cat

## Obtain the mass or radius values
RADCOLS = np.array(['st_rad', 'pl_rade', 'pl_radj', 'pl_ratror'])
MASSCOLS = np.array(['pl_orbincl', 'pl_masse', 'pl_massj', 'pl_msinie', 'pl_msinij', 'pl_cmasse', 'pl_cmassj'])
CATECOLS = ['pl_name', 'hostname', 'sy_pnum', 'discoverymethod', 'pl_orbper']
MASSCATECOLS= ['joveflag', 'mass', 'siniflag']
RADCATECOLS = ['joveflag', 'radius']
RTHRES = 0.645
MTHRES = 0.125
RSRJ = a.R_sun/a.R_jup
RERJ = (a.R_earth/a.R_jup).value
MEMJ = (a.M_earth/a.M_jup).value
MSMJ = a.M_sun/a.M_jup

def columnsJE(df, m, col, const):
    '''
    If the value in units of Jupiter is not available,
    then we multiply the value in Earth units with the ratio.
    '''
    jcol = col + 'j'
    ecol = col + 'e'
    par = np.zeros(len(df))
    par[m[jcol]] = df.loc[m[jcol], jcol]
    earthm = np.logical_and(~m[jcol], m[ecol])
    par[earthm] = df.loc[earthm, ecol] * const

    return par

def getrad(df):
    '''
    Check for where there are no radius values. Then, write in
    those already in units of Jupiter's radius. Convert those
    remaining with units in Earth's radius into Jupiter's radius. All those
    that remain must be in the form of Rp/R*.

    df: the DataFrame we will get the radii for.
    '''
    
    notnanm = np.any(df[RADCOLS[1:]], axis=1)
    raddf = df.loc[notnanm, RADCOLS]
    radm = ~raddf.isnull()
    # Those with Jupiter radius can be just written in.
    rads = columnsJE(raddf, radm, 'pl_rad', RERJ)
    zerom = rads == 0
    rpsr = raddf.pl_ratror[zerom] * raddf.st_rad[zerom]
    rads[zerom] = rpsr * RSRJ

    return np.array(df[notnanm].pl_name), rads

def getmass(df):
    '''
    Check for where there are no mass values. Then, write in
    those already in units of Jupiter's mass. Convert those
    remaining with units in Earth's mass into Jupiter's mass.
    Repeat the procedure for the mass*sini/sini values; there are two
    cases for m*sini, where i exists and where i does not exist.

    df: the DataFrame we will get the mass for.
    '''
    
    notnanm = np.any(df[MASSCOLS[1:]], axis=1)
    massdf = df.loc[notnanm, MASSCOLS]
    massm = ~massdf.isnull()

    # We prioritise those with proper masses.
    masses = columnsJE(massdf, massm, 'pl_mass', MEMJ)
    # Then, we handle those with mass*sin(i)/sin(i)
    tempmass = columnsJE(massdf, massm, 'pl_cmass', MEMJ)
    zerom = masses == 0
    masses[zerom] = tempmass[zerom]
    # Finally, we can handle mass*sin(i)
    masssini = columnsJE(massdf, massm, 'pl_msini', MEMJ)
    ## those which have sini values:
    zerom = np.logical_and(masses == 0, ~np.isnan(massdf.pl_orbincl))
    sini = np.sin(massdf.pl_orbincl[zerom] * 180/np.pi)
    masses[zerom] = masssini[zerom]/np.abs(sini)
    ## those which do not have sinivalues
    zerom = masses == 0
    masses[zerom] = masssini[zerom]

    return np.array(df[notnanm].pl_name), masses, zerom

def getParDF(data, cutoff, parcols, cat, syscols=CATECOLS):
    '''
    data should contain: pln, par and if it is mass, then the siniflag.
    '''
    pln = data[0]
    df = pd.DataFrame(columns=np.append(syscols, parcols))

    # Organising the system-related statistics.
    df = cat.loc[np.isin(cat.pl_name, pln), syscols]
    _, dfdex, pldex = np.intersect1d(df.pl_name, pln, return_indices=True)
    df[syscols] = np.array(df)[dfdex]
    # the parameter-based statistics.
    df[parcols] = np.transpose(np.array([data[1, pldex]>cutoff, *data[1:, pldex]]))
    
    return df

def getCateDF(df, mthres=MTHRES, rthres=RTHRES):
    '''
    '''
    transm = np.logical_or(df.discoverymethod == 'Transit', df.discoverymethod == 'Transit Timing Variations')
    ## Those which are transits are taken for their radius foremost.
    rpln, radj = getrad(df[transm])
    missrad = df[transm][~np.isin(df[transm].pl_name, rpln)]
    ## Those which are TTVs or RVs are taken for their mass.
    mplnT, massjT, siniflagT = getmass(missrad)
    mpln, massj, siniflag = getmass(df[df.discoverymethod == 'Radial Velocity'])
    mpln, massj, siniflag = np.append(mpln, mplnT), np.append(massj, massjT), np.append(siniflag, siniflagT)    

    ## Getting the dataframe which categories the original dataframe (df)
    print(rthres, mthres)
    raddf = getParDF(np.array([rpln, radj]), rthres, RADCATECOLS, df)
    massdf = getParDF(np.array([mpln, massj, siniflag]), mthres, MASSCATECOLS, df)
    # Adding back in the missing entries.
    missednames = np.setdiff1d(df.pl_name, np.append(rpln, mpln))
    missdf = df.loc[np.isin(df.pl_name, missednames), CATECOLS]
    
    return pd.concat([massdf, raddf, missdf])

## For the MMR calculation!
fpairs = lambda arr: np.transpose([arr[:-1], arr[1:]])
deltaEq = lambda Pout, Pin, p, q: (Pout/Pin)/(p/q) - 1
FIRSTORDER = np.transpose([np.arange(2, 7), np.arange(1, 6)])
SECONDORDER = np.transpose([np.arange(3, 10, 2), np.arange(1, 8, 2)])
MMRCOLS = np.array(['firstMMR', 'firstdelta', 'secondMMR', 'seconddelta'])
MMRDFCOLS = np.append(np.array(['hostname', 'pnumflag', 'nanflag', 'pairname']), MMRCOLS)

def pairMMR(pout, pin, order):
    '''
    Finding the pair values for the MMR, this looks through all the possible ratios.
    '''
    testdelta = deltaEq(pout, pin, order[:, 0], order[:, 1])
    minIdx = np.argmin(np.abs(testdelta))
    mmrPair = ':'.join(np.array(order[minIdx], dtype=str))
    return testdelta[minIdx], mmrPair

def sysMMRdf(sys, mfunc=None, cols=MMRDFCOLS):
    '''
    Separate our cases into those without pairs, one pair and multiple pairs.
    Considering the exceptions:
    - There is only one planet in the system and we can't advance further
    - There are missing periods in this system.
    test for exceptions: sysMMRdf(catedf[catedf.hostname == 'HD 133131 B'])

    The paramter mfunc needs to be a function!!! e.g. 
    discm = lambda df: np.isin(df.discoverymethod, ['Transit', 'Transit Timing Variations'])
    mfunc=discm
    '''

    df = pd.DataFrame(columns=cols)
    ## System-level information
    pairL = len(sys) - 1 # possible pairs
    # If there is only one planet in the system and we can't advance further.
    if pairL == 0:
        df.loc[0, ['hostname', 'pnumflag']] = [sys.index[0], 1]
        return df
    df['hostname'] = sys.index[:pairL]
    df['pnumflag'] = 0
    # Double check that there are the correct number of planets vs entries!
    if len(sys.index) != np.array(sys.sy_pnum)[0]:
        df['pnumflag'] = 1

    ## Pair information.
    # Sorting the periods so that the longest period is first.
    sys = sys.sort_values('pl_orbper', ascending=False)
    namep = fpairs(sys.pl_name)
    df['pairname'] = np.array(['-'.join(pair) for pair in namep])

    ## Handling the periods!
    periodp = np.array(fpairs(sys.pl_orbper), dtype=float)        
    noNan = np.all(~np.isnan(periodp), axis=1)
    df['nanflag'] = (~noNan).astype(int)
    if np.all(~noNan):
        return df
    # if we are considering a selection on the data.
    if mfunc is not None:
        m = mfunc(sys)
        m = np.all(fpairs(m), axis=1) 
        noNan = np.logical_and(noNan, m)
    periodp = periodp[noNan]
    
    ## Looping through the periods to determine their MMR 
    ppairL = np.sum(noNan) # the number of pairs fufilling our criteria
    mmr1, mmr2 = np.zeros(ppairL, dtype=object), np.zeros(ppairL, dtype=object)
    deltas1, deltas2 = np.zeros((ppairL,)), np.zeros((ppairL,))
    for i, pp in enumerate(periodp):
        deltas1[i], mmr1[i] = pairMMR(*pp, FIRSTORDER)
        deltas2[i], mmr2[i] = pairMMR(*pp, SECONDORDER)
    df.loc[noNan, MMRDFCOLS[-4:]] = np.transpose([mmr1, deltas1, mmr2, deltas2])

    return df

## MMR statistics
def rmDeltaNan(df):
    '''
    Find a mask which removes the null values for the deltas,
    i.e. the planet pairs which did not go through the deltaEq.
    E.g. mmrdf = allmmrdf[rmDeltaNan(allmmrdf)]
    '''
    nullm = np.all(df[MMRCOLS].isnull(), axis=1)
    return ~nullm

def whichdelta(df, returndf=True):
    '''
    We want to find the minimum delta between first and second order.
    Writes an extra column into the dataframe to tell you whether
    the first or second order is the best approximation. 
    '''
    delta = np.array([df.firstdelta, df.seconddelta])
    minidex = np.argmin(np.abs(delta), axis=0)
    minidex += 1

    if not returndf:
        return minidex

    df = df.copy()
    df['which'] = minidex
    return df

def rmOverlap(m, overlap, checkm):
    '''
    overlap: where the condition for both first-order and second-order
             MMR is satisfied.
    checkm: depending on whether this is checking for first-order or second-
            order, this will check if the minimum delta value is for the first-
            order MMR or the second-order MMR.
    '''
    notm = np.logical_and(overlap, checkm)
    m[notm] = False
    return m

def mmrmasks(df, overlap=False):
    '''
    Obtains the mask of the dataframe where there is first order or
    second order mmr. If overlap is not allowed, then we should treat
    the values which are both in first and second order by comparing
    the minimum delta values!
    '''

    m1 = np.logical_and(np.array(df.firstdelta, dtype=float) >= -0.015, np.array(df.firstdelta, dtype=float) < 0.03)
    m2 = np.logical_and(np.array(df.seconddelta, dtype=float) >= -0.015, np.array(df.seconddelta, dtype=float) < 0.015)
    if overlap:
        return m1, m2

    overlap = np.logical_and(m1, m2)  
    try: # in case the df does not have the 'which' column.
        deltacheck = np.array(df.which)
    except AttributeError: 
        deltacheck = whichdelta(df, returndf=False)
    m1 = rmOverlap(m1, overlap, deltacheck == 2)
    m2 = rmOverlap(m2, overlap, deltacheck == 1)
    
    return m1, m2

def multiMMRdf(df):
    '''
    Returns the dataframe of those pairs which are in systems with > 1
    pairs in first-order or second-order MMR, but note this will include
    pairs that are not in MMR!
    '''
    m1, m2 = mmrmasks(df)
    mmrpresent = np.logical_or(m1, m2)
    sysN, sysC = np.unique(df[mmrpresent].hostname, return_counts=True)
    multim = np.isin(df.hostname, sysN[sysC > 1])
    return df[multim]

def separateOrders(df):
    '''
    We separate the first order from the second order as to 
    properly replicate Dai et.al. This is necessary because there
    are those in first order resonance which have minimum deltas as 2.
    '''
    m1, m2 = mmrmasks(df)

    try: np.array(df.which) # to check for required column
    except AttributeError: 
        df = whichdelta(df)
        
    order1 = np.logical_or(m1, df.which == 1)
    order2 = np.logical_or(m2, df.which == 2)

    return order1, order2

def mmrStats(alldf):
    '''
    
    '''
    df = alldf[rmDeltaNan(alldf)]
    df = whichdelta(df)
    sysN, sysC = np.unique(df.hostname, return_counts=True)
    print(f'{len(df)} possible pairs catalogued and {len(sysN)} systems in our DataFrame.')
    for overlap in [True, False]:
        m1, m2 = mmrmasks(df, overlap=overlap)
        print(f'If the overlap is {overlap}, there are {np.sum(m1)} first-order and {np.sum(m2)} second-order MMRs.')
    print(f'There are {len(np.unique(df.hostname[np.logical_or(m1, m2)]))} systems hosting resonant pairs.')
    multidf = multiMMRdf(df)
    print(f'For multi-resonant systems: {len(np.unique(multidf.hostname))} systems with {len(multidf)} pairs out of {len(sysN[sysC > 1])} systems with > 1 pairs.')

    nandf = alldf[np.any(alldf.isnull(), axis=1)]
    ## To handle the nan-cases if they exist:~
    if nandf.empty:
        print(f'There are no nan values in the original dataframe.')
        return None
    othercols = df.columns[~np.isin(df.columns, np.append(np.array(['which']), MMRDFCOLS))]
    if not othercols.empty: # Checking the cases for if there are other than the default columns.
        othernullm = np.any(df[othercols].isnull(), axis=1)
        print(f'There are the other columns {othercols}, for which {np.sum(othernullm)} rows have nan value in them.')
    # Checking the missing pairs.
    mmrnan = alldf[~rmDeltaNan(alldf)]
    print(f'However, there are {len(mmrnan)} pairs for which deltas were not calculated for, this may be due to \
        \n 1. The catalogue planet count and catalogue number of entries misalignment: {np.sum(alldf.pnumflag > 0)} \
        \n 2. Missing periods from the entries: {np.sum(alldf.nanflag > 0)} pairs with one or more missing periods \
        \n 3. Using a mask to filter out certain planets if they do not match a given criteria.')
    
    return nandf


## Plotting the Dai et. al histogram!
ABSTHRES = 0.05
PARS = {'colour':['tab:blue', 'tab:green'], 'limit':[0.03, 0.015]}

def mmrBar(data, m, ax, **kwargs):
    '''
    '''
    labels, hist = np.unique(data[m], return_counts=True)
    ratios = [int(ratio.split(':')[0])/int(ratio.split(':')[1]) for ratio in labels]
    ax.plot(ratios, (hist/len(data))*100, **kwargs)
    for i in ratios:
        ax.axvline(x=i, color='slategrey', ls=':')
    return ax, (ratios, labels)

def mmrbarPlot(df, ax, yformat=True, xformat=True):
    '''
    '''
    m1, m2 = mmrmasks(df)
    ax, first = mmrBar(df.firstMMR, m1, ax, color='tab:blue', marker='o', ms=8, label='1st Order MMR')
    ax, second = mmrBar(df.secondMMR, m2, ax, color='tab:red', marker='*', ms=12, label='2nd Order MMR')
    ax.set_xticks(np.append(first[0], second[0]), labels=np.append(first[1], second[1]), rotation='vertical', fontsize=13)
    ax.legend()
    if yformat:
        ax.set_yticks(np.arange(0, 14, 2))
        ax.set_ylabel('Fraction (%)')
    if xformat:
        ax.set_xlabel('Period Ratio')
    
    return ax


def mmrHist(data, ax, binNum, **kwargs):
    '''
    To plot the actual histogram!
    '''
    delta = np.array(data, dtype=float)
    mmr = delta[np.abs(delta) < ABSTHRES]
    bins = np.linspace(-ABSTHRES, ABSTHRES, binNum+1)
    mmrH, mmrBins = np.histogram(delta, bins=bins)
    ax.hist(mmrBins[:-1], bins, weights=mmrH, **kwargs)
    
    return ax, mmrBins

def mmrHistPlot(delta, mult, ax, binNum, order):
    '''
    The plot of the histogram, complete with axis labels.
    '''
    ax, bins = mmrHist(delta, ax, binNum, color=PARS['colour'][order], alpha=0.35, label='All')
    ax, _ = mmrHist(mult, ax, bins, color=PARS['colour'][order], alpha=0.85, label='Multi')
    ax.axvline(x=-0.015, color='tab:red', ls=':', lw=3)
    ax.axvline(x=PARS['limit'][order], color='tab:red', ls=':', lw=3)
    ax.set_ylabel('Number of Pairs')
    ax.legend(fontsize=12)

    return ax

def plotSpecs(ax, logscale):
    '''
    Specifications for the tick parameters and for the logscale.
    logscale: can be an integer or a list.
    '''
    ax.tick_params(direction='in', which='major', bottom=True, top=True, \
                   left=True, right=True, length=10, width=2)
    ax.tick_params(direction='in', which='minor', bottom=True, top=True,  \
                   left=True, right=True, length=4, width=2)

    if logscale==1:
        ax.set_xscale('log')
        ax.set_yscale('log')
    elif logscale==2:
        ax.set_xscale('log')
    elif logscale==3:
        ax.set_yscale('log')
        
    return ax
    
def setupPlot(sizeTuple, logscale=1, fontsize=16, scalar=True):
    '''
    To format single plots uniformly. The sizeTuple is a tuple.
    logscale: should be an integer if trying to get axis in logscale.
    scalar: allows us to format the x and y axis as scalars.
    '''

    matplotlib.rcParams.update({'font.size': fontsize}) #adjust font
    matplotlib.rcParams['axes.linewidth'] = 2.0
    
    fig = plt.figure(figsize=sizeTuple) #adjust size of figure
    ax = plt.axes()
    ax = plotSpecs(ax, logscale)

    if scalar:
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    
    return fig,ax

def setupPlots(sizeTuple, row=1, col=2, logscale=1, fontsize=16, scalar=True, **kwargs):
    '''
    Uses the same style as setupPlot but allows for multiple plots.
    logscale can be an integer or it can be an iterable, i.e. list.
    scalar: allows us to format the x and y axis as scalars.
    '''
    
    matplotlib.rcParams.update({'font.size': fontsize}) # adjust font
    matplotlib.rcParams['axes.linewidth'] = 2.0

    # If all the plots should be on the same scale, then the user can input an integer.
    if isinstance(logscale, int):
        logscale = np.repeat(logscale, row*col)
    
    fig, axs = plt.subplots(nrows=row, ncols=col, figsize=sizeTuple, **kwargs) # adjust size of figure
    for i, ax in enumerate(axs.flatten()):
        ax = plotSpecs(ax, logscale[i])
        if scalar:
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    
    return fig, axs


def mmrHistFig(figsize, df, binNum=40, mfunc=None, which=True):
    '''
    The figure of first and second order MMR!
    '''
    multires = multiMMRdf(df)
    if mfunc is not None:
        df = df[mfunc(df)]
        multires = multires[mfunc(multires)]
    
    fig, axs = setupPlots(figsize, row=2, col=1, sharex=True, logscale=0)
    if which:
        o1, o2 = separateOrders(df)
        om1, om2 = separateOrders(multires)
        axs[0] = mmrHistPlot(df.firstdelta[o1], multires.firstdelta[om1], axs[0], binNum, 0)
        axs[1] = mmrHistPlot(df.seconddelta[o2], multires.seconddelta[om2], axs[1], binNum, 1)
    else:
        axs[0] = mmrHistPlot(df.firstdelta, multires.firstdelta, axs[0], binNum, 0)
        axs[1] = mmrHistPlot(df.seconddelta, multires.seconddelta, axs[1], binNum, 1)
        
    axs[0].set_title('First Order Mean Motion Resonance')
    axs[1].set_title('Second Order Mean Motion Resonance')
    axs[1].set_xlabel('Delta')

    return fig
