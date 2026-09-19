import sys
from pathlib import Path
funcdir = str((Path(__file__).resolve()).parent)

import h5py
import copy
import rebound
import numpy as np
import pandas as pd
from tqdm import tqdm
from rebound import hash as h
from collections import defaultdict
# Functionalities written myself.
sys.path.insert(0, funcdir)
import general as gen
import mmrdiagram as mm

simelements = np.array(['P', 'm', 'e', 'inc', 'Omega', 'omega', 'M'])
cosimelements = np.array(['P', 'm', 'e', 'inc', 'pomega', 'M'])
saveorbs = np.array(['a', 'P', 'e', 'inc', 'omega', 'Omega', 'l', 'pomega'])

def checkOrbNaN(row, orbels):
    '''
    Checking the orbital element array which is used
    to input parameters into the rebound simulation!
    We remove the nan values. 

    df (DataFrame): the dataframe where we take inputs.
    orbels (np array): the array of orbital elements.
    '''

    existsm = row[row.index[np.isin(row.index, orbels)]].notna()
    if not np.all(existsm):
        invalidelements = existsm[~existsm].index
        print(f'Invalid values for {invalidelements}; removing.')
        orbels = np.setdiff1d(orbels, invalidelements)
    
    return orbels

def configSim(df, orbel, returnhash=True, verbose=True, units=('AU', 'yr', 'Msun')):
    '''
    Setting up our simulation and filtering for the correct
    rows within our dataframe (df) by sysname (str).
    Note: we use the period to initiate our simulation because
    it tends to be more precisely determined.

    df (DataFrame):
    orbel (np array): 
    returnhash (bool):
    verbose (bool):
    units (tuple): 
    '''

    sim = rebound.Simulation()
    sim.units = units
    hashmap = {}
    if verbose:
        print(f'Our units are {units} and G = {sim.G}.')

    df = df.copy() # So the original dataframe is not modified
    if len(orbel) != len(df):
        orbel = np.tile(orbel, (len(df), 1))
    df = df.sort_values(by='P')

    # Loop through to add the particles (planets) to the simulation.
    for i, (idx, row) in enumerate(df.iterrows()):        
        if len(sim.particles) < 1: # Adding the star
            
            if verbose: # The only parameter considered is mass.
                print(f'Added star with m = {row.mstar} Msun.')
            sim.add(m=row.mstar, hash='star')
            # hashmap['star'] = h('star')
        checkedarr = checkOrbNaN(row, orbel[i])
        orbdict = row[checkedarr].to_dict()
        
        if verbose: 
            printstr = f'Added {idx} with:'
            for key, val in orbdict.items():
                if val == 0: decpoint = 1
                else: decpoint = -1 * (np.floor(np.log10(np.abs(val)))) + 2
                printstr += f'\n {key} = {np.round(val, int(decpoint))}'
            print(printstr) 

        orbdict['hash'] = idx
        hashmap[idx] = h(idx)
        sim.add(**orbdict) # Adding planet based on orbital elements
  
    sim.move_to_com() 
    if returnhash: return sim, hashmap
        
    return sim

def getbounds(sim, buff=1.1):
    '''
    Using a and the eccentricity to get apoapsis! And then use a 
    buffer factor to get the limits of the plots.
    '''
    outeridx = np.argmax([porbit.a for porbit in sim.orbits()])
    maxdis = sim.orbits()[outeridx].a*(1 + sim.orbits()[outeridx].e)    
    return -buff*maxdis, buff*maxdis

def orbelementdf(sim, orbels, hashmap=None, indexstr=''):
    '''
    Can account for the case where we do not have particle names.
    Otherwise, we need a dictionary or list/array/tuple of names.
    Getting the orbital elements specified by orbels from the sim.

    sim: rebound simulation
    hashmap (list, np array, dict): names of particles or dictionary
    orbels (list or np array): the names of the particles. 
    indexstr (str): to distingish dataframes if necessary
    '''

    angmom = sim.angular_momentum()

    if hashmap is None:
        particles = sim.particles[1:]
        pnames = np.arange(1, len(particles)+1)
    else:
        if isinstance(hashmap, dict):
            pnames = list(hashmap.keys())
        elif isinstance(x, (list, tuple, np.ndarray)):
            pnames = hashmap
        particles = [sim.particles[name] for name in pnames]        

    for i, particle in enumerate(particles):
        porb = particle.orbit() # default is Jacobi!
        partdict = {ele: getattr(porb, ele) for ele in orbels}
        pdf = pd.DataFrame(partdict, index=[f'{pnames[i]}'])
        pdf['angmom'] = [(angmom.x, angmom.y, angmom.z)]

        if i == 0: df = pdf
        else: df = pd.concat([df, pdf])
        
    return df

def rotate2invariant(sim):
    '''
    Rotating so that the invariant plane is now the x-y plane
    by angular momentum as the z-axis.

    sim: rebound simulation    
    '''
    rotmatrix = rebound.Rotation.to_new_axes(newz=sim.angular_momentum())
    sim.rotate(rotmatrix)

def formatsave(savearr, savevars, pns):
    '''
    savearr[pnum, :, i] = np.array([getattr(particles[pn], e) for e in savevars])
    '''
    savedict = {}
    for i, pn in enumerate(pns):
        savedict[pn] = dict(zip(savevars, savearr[i]))
    return savedict

def rotatesimdf(sim, simhash, df, rotatedfelements=saveorbs, \
                boundd0=None, boundd1=None, plot=False):
    '''
    '''
    ogsim = sim.copy()    
    ogorbdf = orbelementdf(sim, rotatedfelements, simhash)
    rotate2invariant(sim)
    rotorbdf = orbelementdf(sim, rotatedfelements, simhash)
    
    if plot:
        fig, axs = gen.setupPlots((15, 10), row=2, col=3, logscale=0)
        if boundd0 == None:
            boundd0 = {'x': getbounds(ogsim), 'y': (-0.05, 0.05), 'z': getbounds(ogsim)}
        elif isinstance(boundd0, float):
            boundd0 = {'x': getbounds(ogsim), 'y': getbounds(ogsim), 'z': (-boundd0, boundd0)}
        axs[0, :] = orbitplot(ogsim, fig, axs[0, :], boundd=boundd0)
        if boundd1 == None:
            boundd1 = {'x': getbounds(sim), 'y': getbounds(sim), 'z': (-0.05, 0.05)}
        elif isinstance(boundd1, float):
            boundd1 = {'x': getbounds(sim), 'y': getbounds(sim), 'z': (-boundd1, boundd1)}
        axs[1, :] = orbitplot(sim, fig, axs[1, :], boundd=boundd1)
        fig.tight_layout()
        fig.show()

    compdf = (rotorbdf.round(3)).compare(ogorbdf.round(3), \
              align_axis='columns', result_names=('Rot', 'OG'))
    compcols = np.unique([pair[0] for pair in compdf.columns])
    rotated = df.copy()
    rotated.update(rotorbdf[compcols])

    return sim, rotated, compdf

def nbodyint_whfast(sys, savevars, pns, nsteps=10**4, tmax=1000, expectedstart=0):
    '''
    To get the list of the orbital element names:
    [name for name, dtype in sys.orbits()[0]._fields_]

    The varnames must match the rebound notation!
    '''

    skipsteps = int(np.ceil(tmax/(sys.dt*nsteps)))
    times = np.zeros((nsteps, ))
    savearr = np.zeros((len(pns), len(savevars), nsteps))

    if sys.t != expectedstart:
        print('Returning zero arrays because not at expected start-time.')
        return times, savearr

    for i in tqdm(range(nsteps)):
        particles = sys.particles
        times[i] = sys.t
        for pnum, pn in enumerate(pns):    
            savearr[pnum, :, i] = np.array([getattr(particles[pn], e) for e in savevars])

        try: sys.steps(skipsteps)
        except rebound.Encounter as error:
            print(f'{error} at {np.round(sys.t, 2)} years!')
            return times[:i], formatsave(savearr[:, :, :i], savevars, pns)
            
        if i < nsteps-1 and sys.t >= tmax:
            return times[:i+1], formatsave(savearr[:, :, :i+1], savevars, pns)
            
    return times, formatsave(savearr, savevars, pns)

def nbodyint_ias15(sys, savevars, pns, nsteps=10**4, tmax=1000, expectedstart=0, return_timestep=False):
    '''
    Integrating with ias15! We control the time because the 
    stepsize is flexible. 
    '''
    times = np.linspace(0, tmax, nsteps)
    savearr = np.zeros((len(pns), len(savevars), nsteps))
    timestep = np.zeros((nsteps,))

    if sys.t != expectedstart:
        print('Returning zero arrays because not at expected start-time.')
        return times, savearr

    for i in tqdm(range(nsteps)):
        try: # to get the first step!
            particles = sys.particles
            for pnum, pn in enumerate(pns):
                savearr[pnum, :, i] = np.array([getattr(particles[pn], e) for e in savevars])
            sys.integrate(times[i])
            timestep[i] = sys.dt

        except rebound.Encounter as error:
            print(f'{error} at {np.round(sys.t, 2)} years!')
            return times[:i], formatsave(savearr[:, :, :i], savevars, pns)

    if return_timestep:
        return times, timestep, formatsave(savearr[:, :, :i+1], savevars, pns)
    return times, formatsave(savearr[:, :, :i+1], savevars, pns)
    

## Plotting for the orbits!
def getorbitbounds(sim, bounds):
    '''
    The bounds of the simulation depend on the semi-major
    axis and the inclination! For the former, amax, and for
    inclination, this defines which axis we shorten bc we
    assume close to coplanar configurations. 
    '''
    if isinstance(bounds, dict): return bounds
    if isinstance(bounds, float): bbs = (-bounds, bounds)
    elif isinstance(bounds, tuple): bbs = bounds

    amax = getbounds(sim)
    maxinc = np.max([porbit.inc for porbit in sim.orbits()])
    if maxinc < 10*np.pi/180 or maxinc > 170*np.pi/180:
         return {'x': amax, 'y': amax, 'z': bbs}
    return {'x': amax, 'y': bbs, 'z': amax}

def orbitplot(sim, fig, axs, boundd):
    '''
    Visualise the initial system layout, a modification
    from Rebound because of our ~90 degree inclination.
    Controls the bounds by a2 and e2 as this is the outer planet.

    sim (REBOUND simulation)
    axs (list or array): should be length = 3
    boundd (dict): in the form of: {'x': (-0.1, 0.1), \
                                    'y': (-0.1, 0.1), \
                                    'z': (-0.1, 0.1)}
    '''
    rebound.OrbitPlot(sim, fig=fig, ax=axs[0], projection="xz", \
                      color=True, figsize=(3, 3), periastron=True)
    rebound.OrbitPlot(sim, fig=fig, ax=axs[1], projection="xy", \
                      color=True, figsize=(4, 4), periastron=True)
    rebound.OrbitPlot(sim, fig=fig, ax=axs[2], projection="yz", \
                      color=True, figsize=(4, 4), periastron=True)
    
    axislabels = [['x', 'z'], ['x', 'y'], ['y', 'z']]
    for i in range(0, len(axs)):
        axs[i].tick_params(axis="both", length=0)
        axs[i].set_xlabel(f'{axislabels[i][0]} (au)')
        axs[i].set_ylabel(f'{axislabels[i][1]} (au)')
        axs[i].set_title(f'{axislabels[i][0]}-{axislabels[i][1]} Plane')
        axs[i].set_xlim(*boundd[axislabels[i][0]])
        axs[i].set_ylim(*boundd[axislabels[i][1]]) 
        
    return axs


class SysPars():
    
    def __init__(self, sysname, df):
        self.sysname = sysname
        self.order = (1, 2)
        self.sysdf = df
        self.orbelements = saveorbs
        
        self.initvbose = False
        self.initkey = 'P'
        self.initsysvals = [0, 0]
        self.initsim = None
        self.initdf = None
        
        self.configvbose = False
        self.simelements = simelements
        self.pltsim = False
        self.pltbounds = 0.05
        
        self.rotate = True
        self.rotatvbose = False # unused as of now!
        self.rotatsysvals = [0, 0]
        self.rotatsim = None
        self.rotatcmpdf = None
        self.rotatdf = None

        self.intvbose = False
        self.integrator = 'whfast'
        # For GJ 876, M18 use 0.15 days (d~2 days)
        self.dt = 0.05/365.25 # days to years
        self.intimes = [5000, 20]
        self.intsteps = [10**5, 10**4]
        self.intelements = saveorbs
        self.Pstars = []
        self.astars = []

        self.checkvbose = False
        self.dyndfs = []
        self.savedyn = False
        self.saveint = False
        self.savedir = lambda file: f'/home/sliu/memordia/data/systems/{file}'

    def simsetup(self, df=None):
        '''
        Initialise the simulation and check if plotting.
        Return at this point if no rotation. Otherwise,
        rotate the simulation, compare orbital elements and
        plot depending on configuration. 
        '''
        if df is None: df = self.sysdf
        sim, shash = configSim(df, self.simelements, \
                                  verbose=self.configvbose)
        self.initsim = sim.copy()
        self.initdf = orbelementdf(sim, self.orbelements, shash)
        
        if not self.rotate:
            if self.pltsim:
                bbdict = getorbitbounds(sim, bounds=self.pltbounds)
                fig, ax = gen.setupPlots((15, 5), col=3, logscale=0)
                ax = orbitplot(sim, fig, ax, boundd=bbdict)
                fig.tight_layout()
                fig.show()

            return sim, shash

        ## Handling the situation with rotation.
        rotate2invariant(sim)
        self.rotatsim = sim.copy()
        self.rotatdf = orbelementdf(sim, self.orbelements, shash)
        self.rotatcmpdf = ((self.rotatdf).round(3)).compare((self.initdf).round(3), \
                            align_axis='columns', result_names=('Rot', 'OG'))
        ## Calculating the updated system values.
        rcols = np.unique([pair[0] for pair in (self.rotatcmpdf).columns])
        rotated = (self.sysdf).copy()
        rotated.update(self.rotatdf[rcols])
        self.rotatsysvals = mm.quickndirty(rotated, verbose=False, \
                            order=self.order)[self.initkey]

        if self.pltsim:
            fig, axs = gen.setupPlots((15, 10), row=2, col=3, logscale=0)
            bbdict = getorbitbounds(self.initsim, bounds=self.pltbounds)
            axs[0, :] = orbitplot(self.initsim, fig, axs[0, :], boundd=bbdict)
            bbdict = getorbitbounds(self.rotatsim, bounds=self.pltbounds)
            axs[1, :] = orbitplot(self.rotatsim, fig, axs[1, :], boundd=bbdict)
            fig.tight_layout()
            fig.show()

        return sim, shash

    def save2h5(self, intimes, intdicts):
        '''
        '''
        with h5py.File(self.savedir(f'{self.sysname}.hdf5'), 'w') as f:
            
            for i, (t, st) in enumerate(zip(self.intimes, self.intsteps)):
                ngroup = f.create_group(f'{self.sysname}(t{t})(step{st})')
                ngroup.create_dataset('t', data=intimes[i])
                
                if self.savedyn:
                    dyndf = self.dyndfs[i]
                    for col in dyndf.columns:
                        ngroup.create_dataset(col, data=dyndf[col])
    
                if self.saveint:
                    idict = intdicts[i]
                    for pn, pdict in idict.items():
                        planetgroup = ngroup.create_group(f'{pn}')
                        for orbel, arr in pdict.items():
                            planetgroup.create_dataset(orbel, data=arr)
    
    def syscharacter(self):
        '''
        gjdf = gen.validate(table[table.sysname == 'GJ 876'].copy(), \
                      index=True, convertdict=gjconvert)

        get the initial characterisation
        set up the simulation
        perform the integration as necessary
        '''

        initsysvals, diagdf = mm.quickndirty(self.sysdf, verbose=self.initvbose, \
                                             order=self.order, return_df=True)
        self.initsysvals = initsysvals[self.initkey]
        ## Initialising the simulation
        sim, shash = self.simsetup(diagdf)
        sim.integrator = self.integrator
        sim.dt = self.dt # days to years

        intimes = []
        intdicts = []
        for i, (tmax, steps) in enumerate(zip(self.intimes, self.intsteps)):

            if self.intvbose:
                print(f'Starting integration {i+1}/{len(self.intimes)},' \
                      f' {self.integrator} up to {tmax} with {int(steps)}!')
        
            t, idict = nbodyint_whfast(sim.copy(), self.intelements, \
                        list(shash.keys()), nsteps=steps, tmax=tmax)
            intimes.append(t)
            intdicts.append(idict)
            astar, Pstar = gen.timeAverage(idict, verbose=self.intvbose)
            (self.Pstars).append(Pstar)
            (self.astars).append(astar)

            ddf = mm.mkdiagdf(t, idict, self.sysdf, check=self.checkvbose, \
                              order=self.order)
            (self.dyndfs).append(ddf)
            # savefile = self.savedir(f'{self.sysname}({int(tmax)}).csv')
            # if self.savecalc: ddf.to_csv(savefile)

        if self.saveint or self.savedyn: self.save2h5(intimes, intdicts)
        return intimes, intdicts


formatd = {'marker':'.', 's':1, 'bcolour':'tab:blue', \
           'ccolour':'tab:orange', 'thetacolour':'tab:green'}
def evolutionplot(time, kep9b, kep9c, axs=None, verbose=False, formatdict=None):
    '''
    '''
    if axs is None:
        fig, axs = gen.setupPlots((10, 12.5), row=5, logscale=0)
        showfig = True
    else: showfig = False
    
    thetab = gen.thetacalc(kep9c['l'], kep9b['l'], kep9b['pomega'])
    thetac = gen.thetacalc(kep9c['l'], kep9b['l'], kep9c['pomega'])
    astar = astarb, astarc = np.mean(kep9b['a']), np.mean(kep9c['a'])
    Pstar = Pstarb, Pstarc = np.mean(kep9b['P']), np.mean(kep9c['P'])
    if verbose:
        print(f'The time-averaged semi-major axis for b is {np.round(astarb, 3)}, and {np.round(astarc, 3)} for c.')
        print(f'The time-averaged period for b is {np.round(Pstarb, 3)} and {np.round(Pstarc, 3)} for c.')

    if formatdict is None: formatdict = copy.deepcopy(formatd)
    colours = (formatdict.pop('bcolour'), formatdict.pop('ccolour'), \
               formatdict.pop('thetacolour'))
    
    for i, kep9plan in enumerate([kep9b, kep9c]):
        axs[0, i].scatter(time, kep9plan['a'], color=colours[i], **formatdict)
        axs[0, i].axhline(y=astar[i], ls='dashed', color='black', lw=2)
        axs[1, i].scatter(time, kep9plan['e'], color=colours[i], **formatdict)
        axs[2, i].scatter(time, kep9plan['inc']*180/np.pi, color=colours[i], **formatdict)
        pomega = kep9plan['pomega']%(2*np.pi)
        axs[3, i].scatter(time, pomega*180/np.pi, color=colours[i], **formatdict)

        if i == 0:
            axs[0, i].set_ylabel('a (AU)')
            axs[1, i].set_ylabel('eccentricity')
            axs[2, i].set_ylabel('i (degrees)')
            axs[3, i].set_ylabel('pomega (degrees)')

    axs[4, 0].scatter(time, thetab*180/np.pi, color=colours[-1], **formatdict)
    axs[4, 0].set_ylabel(r'$\theta$')
    axs[4, 1].scatter(time, thetac*180/np.pi, color=colours[-1], **formatdict)

    if not showfig: return axs
    fig.tight_layout()
    fig.show()