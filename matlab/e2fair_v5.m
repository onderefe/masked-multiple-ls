function e2fair_v5(quick)
% E2FAIR_V5  Part 2 of the v4->v5 revision: the metaheuristics and MILP-OA on
% all 20 instances of each scenario of E2 (same generator and seeds as
% experiments.m), each with the same wall-clock budget T as the BEB search.
% Methods (field v, mk, tm, columns):
%   1 HGA      original two-stage GA, random start
%   2 HGA-R    re-evaluated GA, random start
%   3 HGA-R-W  HGA-R with the LSR-ALS-F solution in the initial population
%   4 PSO      random start
%   5 GA-MI    MATLAB ga with integer masks, random start
%   6 GA-MI-W  GA-MI with the LSR-ALS-F solution in the initial population
%   7 MILP-OA  outer approximation, started from LSR-ALS-F (as before)
% BEB is taken from ../results_v4/B2.mat (main run), the fast methods are
% recomputed here (deterministic). Output: ../results_v5/E2fair.mat
% Toolboxes: Parallel Computing, Global Optimization (ga), Optimization
% (intlinprog).
here = fileparts(mfilename('fullpath')); addpath(here);
if nargin < 1, quick = true; end
if quick, n = 1; T = 2; out = fullfile(here,'..','results_v5_quick');
else,     n = 20; T = 20; out = fullfile(here,'..','results_v5'); end
if ~exist(out,'dir'), mkdir(out); end
if isempty(gcp('nocreate'))
    cl = parcluster('Processes');
    js = fullfile(tempdir,'mbls_jobs'); if ~exist(js,'dir'), mkdir(js); end
    cl.JobStorageLocation = js; parpool(cl,2);
end
Sn = {6, 8,  40, 0.00, 1.0, 0.5, 1.0, 'g'
      6, 8,  40, 0.90, 1.0, 0.5, 1.0, 'g'
      6, 8,  40, 0.98, 1.0, 0.5, 1.0, 'g'
      6, 8,  10, 0.90, 1.0, 0.5, 1.0, 'g'
      6, 8,  40, 0.90, 1.0, 0.5, 0.1, 'g'
     10, 8,  40, 0.95, 1.0, 0.5, 1.0, 'g'
      6, 30, 40, 0.95, 1.0, 0.5, 1.0, 'g'
      6, 8,  40, 0.95, 1.0, 0.2, 1.0, 'g'
      8, 8, 101, 0.00, 0.5, 0.5, 1.0, 'p'
      6, 8,  40, 0.98, 0.1, 0.5, 1.0, 'g'};
nS = size(Sn,1); idx = zeros(n*nS,1);
for s = 1:nS, idx((s-1)*n+(1:n)) = (s-1)*20 + (1:n); end   % instance numbers of E2
info = struct('matlab',version,'date',char(datetime),'T',T,'n',n, ...
    'workers',gcp().NumWorkers); save(fullfile(out,'info.mat'),'info');
t0 = tic; R = cell(numel(idx),1);
parfor k = 1:numel(idx)
    i = idx(k); s = ceil(i/20); seed = 8e6+1000*i;
    [A,B,M,x] = synth(Sn(s,:),seed);
    R{k} = runfair(A,B,M,x,T,seed); R{k}.s = s; R{k}.i = i;
end
R = vertcat(R{:}); save(fullfile(out,'E2fair.mat'),'R','T');
fprintf('E2fair finished in %.0f s\n',toc(t0));
end

function o = runfair(A,B,Mt,xt,T,seed)
U = 5; P = mbls.prep(A,B); nm = 7; [v,mk,tm] = deal(nan(1,nm));
[M,x,J] = mbls.als(P,mbls.lsr(P)); [M5,x5,J5] = mbls.flip(P,M,x,J);
par = struct('nGen',1e6,'nPop',150,'lim',U,'mub',0.2,'muc',0.1, ...
             'sig',0.1,'gam',0.1,'tmax',T);
rng(seed+2,'twister'); par.surum = 'orijinal';
t = tic; g = ga_hizli(A,B,par); rec(1,g.M,toc(t));
rng(seed+3,'twister'); par.surum = 'duzeltilmis';
t = tic; g = ga_hizli(A,B,par); rec(2,g.M,toc(t));
rng(seed+6,'twister'); pw = par; pw.M0 = M5; pw.x0 = x5;
t = tic; g = ga_hizli(A,B,pw); rec(3,g.M,toc(t));
rng(seed+4,'twister'); t = tic; Mp = mbls.pso(P,U,T);  rec(4,Mp,toc(t));
rng(seed+5,'twister'); t = tic; Mg = mbls.gami(P,U,T); rec(5,Mg,toc(t));
rng(seed+7,'twister'); t = tic; Mg = mbls.gami(P,U,T,M5,x5); rec(6,Mg,toc(t));
q = mbls.milp(P,M5,J5,U,T); rec(7,q.M,q.time);
o = struct('v',v,'mk',mk,'tm',tm,'v5',J5,'mk5',isequal(M5,Mt),'c0',P.c0, ...
    'oracle',mbls.cost(P,Mt,mbls.solveX(P,Mt)),'mcert',double(q.cert),'mlb',q.lb);
    function rec(k,Mk,time)
        v(k) = mbls.cost(P,Mk,mbls.solveX(P,Mk)); tm(k) = time; mk(k) = isequal(Mk,Mt);
    end
end

function [A,B,M,x] = synth(c,seed)
rng(seed,'twister'); [p,L,N,rho,a,q,xlo,ty] = c{:};
if ty == 'g'
    A = randn(N,p)*chol((1-rho)*eye(p)+rho*ones(p));
else
    A = linspace(-1,1,N)'.^(0:p-1);
end
M = masks(L,p,q);
x = (xlo+(3-xlo)*rand(p,1)).*sign(randn(p,1));
B = A*(M.*x')' + a*(2*rand(N,L)-1);
end

function M = masks(L,p,q)
while true
    M = double(rand(L,p) < q);
    if all(any(M,1)) && all(any(M,2)), return; end
end
end
