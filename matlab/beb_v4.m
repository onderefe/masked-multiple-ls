function beb_v4(quick)
% BEB_V4  Re-runs BEB with the v4 bound on the instances of E1, E2, E3 and
% E5 (same generators and seeds as experiments.m, same LSR-ALS-F start).
% Variants (field V of each result):
%   1 main : ridge scale 1e-12, LSR-ALS-F start (E1, E2, E3, E5)
%   2      : ridge scale 1e-14                  (E1, E2)
%   3      : ridge scale 1e-10                  (E1, E2)
%   4      : pseudoinverse, no ridge            (E1, E2, E5)
%   5      : ridge scale 1e-12, no incumbent    (E1, E2)
% The metaheuristics are not re-run. Output: ../results_v4/B*.mat
% Toolbox: Parallel Computing (parfor); no other toolbox.
here = fileparts(mfilename('fullpath')); addpath(here);
if nargin < 1, quick = true; end
if quick
    out = fullfile(here,'..','results_v4_quick'); n1 = 1; n2 = 1; n3 = 1; n5 = 1; tb = 2;
else
    out = fullfile(here,'..','results_v4'); n1 = 20; n2 = 20; n3 = 10; n5 = 30; tb = 20;
end
if ~exist(out,'dir'), mkdir(out); end
if isempty(gcp('nocreate'))           % separate job storage (the default one
    cl = parcluster('Processes');     % failed once with an I/O error)
    js = fullfile(tempdir,'mbls_jobs'); if ~exist(js,'dir'), mkdir(js); end
    cl.JobStorageLocation = js; parpool(cl,2);
end
VA = struct('rs',{1e-12,1e-14,1e-10,0,1e-12},'cold',{false,false,false,false,true});
info = struct('matlab',version,'date',char(datetime),'tb',tb,'VA',VA, ...
    'workers',gcp().NumWorkers); save(fullfile(out,'info.mat'),'info');

%% E1
t0 = tic; a = [0 0.1 0.5 1]; R = cell(n1*4,1);
parfor i = 1:n1*4
    s = ceil(i/n1); seed = 7e6+1000*i; rng(seed,'twister');
    [A,M,x] = eight(); B = A*(M.*x')' + a(s)*(2*rand(101,8)-1);
    R{i} = runb(A,B,M,x,tb,1:5,VA); R{i}.s = s;
end
R = vertcat(R{:}); save(fullfile(out,'B1.mat'),'R','a'); done('B1',t0)

%% E2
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
t0 = tic; nS = size(Sn,1); R = cell(n2*nS,1);
parfor i = 1:n2*nS
    s = ceil(i/n2); seed = 8e6+1000*i;
    [A,B,M,x] = synth(Sn(s,:),seed);
    R{i} = runb(A,B,M,x,tb,1:5,VA); R{i}.s = s;
end
R = vertcat(R{:}); save(fullfile(out,'B2.mat'),'R'); done('B2',t0)

%% E3
t0 = tic; Ls = [4 8 16 32 64]; ps = [4 6 8 10 12];
D = [6*ones(5,1) Ls'; ps' 8*ones(5,1)]; R = cell(n3*10,1);
parfor i = 1:n3*10
    s = ceil(i/n3); seed = 9e6+1000*i; d = D(s,:);
    [A,B,M,x] = synth({d(1),d(2),40,0.9,1,0.5,1,'g'},seed);
    R{i} = runb(A,B,M,x,tb,1,VA); R{i}.s = s;
end
R = vertcat(R{:}); save(fullfile(out,'B3.mat'),'R','D'); done('B3',t0)

%% E5
t0 = tic; snr = [20 30 40 50 60 80]; Lv = [6 12]; ns = numel(snr);
R = cell(n5*ns*numel(Lv),1);
parfor i = 1:numel(R)
    iL = ceil(i/(n5*ns)); k = i-(iL-1)*n5*ns; s = ceil(k/n5); r = k-(s-1)*n5;
    L = Lv(iL); seed = 1.1e7+1000*(r+100*iL);
    rng(seed,'twister'); p = 6;
    sen = [0.2 0.2; 0.8 0.2; 0.2 0.8; 0.8 0.8]; src = rand(p,2);
    d2 = (sen(:,1)-src(:,1)').^2 + (sen(:,2)-src(:,2)').^2;
    A = 1./(0.2^2+d2); A = A./vecnorm(A);
    M = masks(L,p,0.5); x = 1+2*rand(p,1); F = A*(M.*x')';
    E = randn(4,L); sg = norm(F,'fro')/norm(E,'fro')*10^(-snr(s)/20);
    B = F + sg*E;
    P = mbls.prep(A,B); rng(seed+1,'twister'); t = tic;
    [M1,x1,v1] = mbls.alsMulti(P,200,5); [M1,~,v1] = mbls.flip(P,M1,x1,v1);
    th = toc(t); o = struct('iL',iL,'s',s,'hmk',isequal(M1,M),'th',th, ...
        'vt',mbls.cost(P,M,mbls.solveX(P,M)),'c0',P.c0,'v1',v1);
    for k2 = [1 4]
        b = mbls.bnb(P,M1,v1,3*tb,VA(k2).rs);
        o.V(k2) = pack(b,M,P);
    end
    R{i} = o;
end
R = vertcat(R{:}); save(fullfile(out,'B5.mat'),'R','snr','Lv'); done('B5',t0)
end

function o = runb(A,B,Mt,xt,tb,vs,VA) %#ok<INUSD>
P = mbls.prep(A,B);
[M,x,J] = mbls.als(P,mbls.lsr(P)); [M5,~,J5] = mbls.flip(P,M,x,J);
o = struct('c0',P.c0,'v5',J5,'mk5',isequal(M5,Mt), ...
    'oracle',mbls.cost(P,Mt,mbls.solveX(P,Mt)));
for k = vs
    if VA(k).cold, b = mbls.bnb(P,[],inf,tb,VA(k).rs);
    else,          b = mbls.bnb(P,M5,J5,tb,VA(k).rs); end
    o.V(k) = pack(b,Mt,P);
end
end

function q = pack(b,Mt,P)
v = mbls.cost(P,b.M,mbls.solveX(P,b.M));       % refit (equals b.v unless none found)
q = struct('cert',b.cert,'v',v,'vb',b.v,'lb',b.lb,'mk',isequal(b.M,Mt), ...
    'time',b.time,'nodes',b.nodes,'corr',b.corr,'flip',b.flip,'M',b.M);
end

function done(s,t0), fprintf('%s finished in %.0f s\n',s,toc(t0)); end

function [A,M,x] = eight()
t = (-1:0.02:1)';
A = [sin(5*pi*t)./sqrt(t+2) exp(t).*t.^3 sin(3*pi*t) cos(7*t)./(2+t) t sin(2-t.^2)];
x = [1;-2;-1;-1;1;3];
M = [1 1 0 1 1 1; 1 0 1 0 1 1; 0 1 0 1 1 0; 1 1 1 0 0 0
     0 1 1 0 1 0; 1 1 1 1 0 0; 1 0 1 0 1 0; 0 1 0 0 0 1];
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
