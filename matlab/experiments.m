function experiments(quick)
% EXPERIMENTS  All numerical experiments of the revised paper.
%   experiments(true) : short smoke test (results_quick/)
%   experiments(false): full run (results/), about 2-3 h on 2 workers
% Each part is saved separately. Figures/tables: make_outputs.m
% Toolboxes: Optimization, Global Optimization, Parallel Computing.
% Each worker uses one thread; times are wall-clock times measured while
% both workers were busy. Seeds differ from those of the pilot study that
% was used to choose the methods.
here = fileparts(mfilename('fullpath')); addpath(here);
if nargin < 1, quick = true; end
if quick
    out = fullfile(here,'..','results_quick');
    c = struct('n1',2,'n2',2,'k2',1,'n3',2,'n4',3,'n5',2,'m1',1);
    opt = struct('tb',2,'tm',5,'tp',1,'nGen',300);
else
    out = fullfile(here,'..','results');
    c = struct('n1',20,'n2',20,'k2',5,'n3',10,'n4',50,'n5',30,'m1',5);
    opt = struct('tb',20,'tm',30,'tp',15,'nGen',15000);
end
if ~exist(out,'dir'), mkdir(out); end
info = struct('matlab',version,'cpu',getenv('PROCESSOR_IDENTIFIER'), ...
    'date',char(datetime),'c',c,'opt',opt);
if isempty(gcp('nocreate')), parpool('Processes',2); end
info.workers = gcp().NumWorkers; save(fullfile(out,'info.mat'),'info'); disp(info)

%% E1: the eight-function problem (N=101, p=6, L=8)
t0 = tic; a = [0 0.1 0.5 1]; n = c.n1; R = cell(n*4,1);
parfor i = 1:n*4
    s = ceil(i/n); r = i-(s-1)*n; seed = 7e6+1000*i; rng(seed,'twister');
    [A,M,x] = eight(); B = A*(M.*x')' + a(s)*(2*rand(101,8)-1);
    op = opt; op.meta = true; op.milp = r <= c.m1;
    o = runall(A,B,M,x,op,seed); o.s = s; R{i} = o;
end
R = vertcat(R{:}); save(fullfile(out,'E1.mat'),'R','a'); done('E1',t0)

%% E2: controlled scenarios
%      name                         p  L   N   rho   a   q   xlo  type
Sn = {'S1: baseline',               6, 8,  40, 0.00, 1.0, 0.5, 1.0, 'g'
      'S2: $\rho=0.9$',             6, 8,  40, 0.90, 1.0, 0.5, 1.0, 'g'
      'S3: $\rho=0.98$',            6, 8,  40, 0.98, 1.0, 0.5, 1.0, 'g'
      'S4: $\rho=0.9$, $N=10$',     6, 8,  10, 0.90, 1.0, 0.5, 1.0, 'g'
      'S5: small $|x_j|$, $\rho=0.9$',6,8, 40, 0.90, 1.0, 0.5, 0.1, 'g'
      'S6: $p=10$, $\rho=0.95$',   10, 8,  40, 0.95, 1.0, 0.5, 1.0, 'g'
      'S7: $L=30$, $\rho=0.95$',    6, 30, 40, 0.95, 1.0, 0.5, 1.0, 'g'
      'S8: sparse, $\rho=0.95$',    6, 8,  40, 0.95, 1.0, 0.2, 1.0, 'g'
      'S9: monomials, $p=8$',       8, 8, 101, 0.00, 0.5, 0.5, 1.0, 'p'
      'S10: $\rho=0.98$, $a=0.1$',  6, 8,  40, 0.98, 0.1, 0.5, 1.0, 'g'};
t0 = tic; n = c.n2; nS = size(Sn,1); R = cell(n*nS,1);
parfor i = 1:n*nS
    s = ceil(i/n); r = i-(s-1)*n; seed = 8e6+1000*i;
    [A,B,M,x] = synth(Sn(s,2:end),seed);
    op = opt; op.meta = r <= c.k2; op.milp = r <= c.k2;
    o = runall(A,B,M,x,op,seed); o.s = s; R{i} = o;
end
R = vertcat(R{:}); save(fullfile(out,'E2.mat'),'R','Sn'); done('E2',t0)

%% E3: scaling (rho=0.9, N=40, a=1)
t0 = tic; Ls = [4 8 16 32 64]; ps = [4 6 8 10 12];
D = [6*ones(5,1) Ls'; ps' 8*ones(5,1)]; n = c.n3; R = cell(n*10,1);
parfor i = 1:n*10
    s = ceil(i/n); seed = 9e6+1000*i; d = D(s,:);
    [A,B,M,x] = synth({d(1),d(2),40,0.9,1,0.5,1,'g'},seed);
    op = opt; op.meta = false; op.milp = false;
    o = runall(A,B,M,x,op,seed); o.s = s; R{i} = o;
end
R = vertcat(R{:}); save(fullfile(out,'E3.mat'),'R','D'); done('E3',t0)

%% E4: noise-free identifiability map (Gaussian A, Bernoulli(1/2) masks)
% Instances are classified by the rank tests of the paper:
%   unique : rank K = p and no binary v ~= m_k has kron(v,a_k) in range K
%   not    : rank K < p, or a single column swap keeps range K
%   open   : neither (only multi-column exchanges could decide)
t0 = tic; Ns = [2 3 4]; Lm = 8; n = c.n4; T = cell(numel(Ns),1);
for iN = 1:numel(Ns)
    N = Ns(iN); pm = N*Lm+1; Q = nan(Lm-1,pm,3);
    parfor L = 2:Lm
        q = nan(pm,3);
        for p = 2:N*L+1
            if p > pm, continue; end
            rng(1e7+1e5*N+1e3*L+p,'twister'); z = zeros(1,3); %#ok<PFBNS>
            for r = 1:n
                k = classify(randn(N,p),double(rand(L,p) < 0.5)); z(k) = z(k)+1;
            end
            q(p,:) = z/n;
        end
        Q(L-1,:,:) = reshape(q,1,pm,3);
    end
    T{iN} = Q;
end
save(fullfile(out,'E4.mat'),'T','Ns','Lm','n'); done('E4',t0)

%% E5: simulated on/off source monitoring with p=6 sources > N=4 sensors
% Known geometry: gain 1/(h^2+d^2), columns scaled to unit norm. Unknown:
% constant strengths in [1,3] and L on/off patterns. Gaussian noise.
t0 = tic; snr = [20 30 40 50 60 80]; Lv = [6 12]; n = c.n5;
R = cell(n*numel(snr)*numel(Lv),1); ns = numel(snr);
parfor i = 1:numel(R)
    iL = ceil(i/(n*ns)); k = i-(iL-1)*n*ns; s = ceil(k/n); r = k-(s-1)*n;
    L = Lv(iL); seed = 1.1e7+1000*(r+100*iL);   % same geometry for all SNRs
    rng(seed,'twister'); p = 6;
    sen = [0.2 0.2; 0.8 0.2; 0.2 0.8; 0.8 0.8]; src = rand(p,2);
    d2 = (sen(:,1)-src(:,1)').^2 + (sen(:,2)-src(:,2)').^2;
    A = 1./(0.2^2+d2); A = A./vecnorm(A);
    M = masks(L,p,0.5); x = 1+2*rand(p,1); F = A*(M.*x')';
    E = randn(4,L); sg = norm(F,'fro')/norm(E,'fro')*10^(-snr(s)/20);
    B = F + sg*E;
    P = mbls.prep(A,B); rng(seed+1,'twister'); t = tic;
    [M1,x1,v1] = mbls.alsMulti(P,200,5); [M1,~,v1] = mbls.flip(P,M1,x1,v1);
    th = toc(t); b = mbls.bnb(P,M1,v1,3*opt.tb); xh = mbls.solveX(P,b.M);
    R{i} = struct('iL',iL,'s',s,'cert',b.cert,'mk',isequal(b.M,M), ...
        'hm',mean(b.M(:)==M(:)),'hmk',isequal(M1,M), ...
        'ex',sqrt(mean((xh-x).^2)),'time',th+b.time, ...
        'id',classify(A,M),'v',b.v,'vt',mbls.cost(P,M,mbls.solveX(P,M)), ...
        'condA',cond(A));
end
R = vertcat(R{:}); save(fullfile(out,'E5.mat'),'R','snr','Lv'); done('E5',t0)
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

function M = masks(L,p,q)               % no empty row or column
while true
    M = double(rand(L,p) < q);
    if all(any(M,1)) && all(any(M,2)), return; end
end
end

function k = classify(A,M)              % 1 unique, 2 not unique, 3 open
[N,p] = size(A); L = size(M,1); k = 1;
A = A./vecnorm(A);
K = reshape(permute(A,[1 3 2]).*permute(M,[3 1 2]),[],p);
s = svd(K);
if N*L < p || s(end) < 1e-9*s(1), k = 2; return; end
Q = orth(K); W = double(dec2bin(1:2^L-1)=='1')';
for j = 1:p
    Y = reshape(A(:,j).*reshape(W,1,[]),N*L,[]); Y = Y./vecnorm(Y);
    in = vecnorm(Y - Q*(Q'*Y)) < 1e-9; in(all(W == M(:,j),1)) = false;
    if any(in)
        C = K\Y(:,in);
        if any(abs(C(j,:)) > 1e-7), k = 2; return; end
        k = 3;
    end
end
end
