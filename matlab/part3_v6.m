function part3_v6(part,quick)
% PART3_V6  Experiments for Part 3 of the v6 revision.
%   part3_v6('sharp',q)  : sharpness of the partition condition (Theorem 3)
%                          on small problems, and a worked example
%   part3_v6('finite',q) : finite-L identifiability for activation
%                          probabilities q = 0.3, 0.5, 0.7
%   part3_v6('margin',q) : noise margin, cond(A) and sigma_min(A) versus
%                          statistical mask recovery (instances of E2, E5)
% q = true gives a short smoke test (../results_v6_quick). Results are
% written to ../results_v6/*.mat; figures and tables: report_v6.m.
% Toolboxes: Parallel Computing (parfor; runs serially without a pool).
% No Statistics Toolbox function is used.
if nargin < 2, quick = true; end
here = fileparts(mfilename('fullpath')); addpath(here);
if quick, out = fullfile(here,'..','results_v6_quick');
else,     out = fullfile(here,'..','results_v6'); end
if ~exist(out,'dir'), mkdir(out); end
if isempty(gcp('nocreate'))
    cl = parcluster('Processes');
    js = fullfile(tempdir,'mbls_jobs'); if ~exist(js,'dir'), mkdir(js); end
    cl.JobStorageLocation = js; parpool(cl,2);
end
t0 = tic;
switch part
    case 'sharp',  sharp(out,quick);
    case 'finite', finite(out,quick);
    case 'margin', margin(out,quick,here);
    case 'exact',  exact(out,quick);
    otherwise, error('unknown part %s',part);
end
fprintf('%s finished in %.0f s\n',part,toc(t0));
end

%% ---------------------------------------------------------------------
function sharp(out,quick)
% All masks without zero columns, up to the order of the columns
% (exhaustive when there are at most 'cut' such multisets, otherwise
% 'ns' random masks with independent nonzero columns). For each mask:
%   P : partition condition of Theorem 3 (combinatorial, independent of A)
%   rank test with one Gaussian A: 1 unique, 2 not unique, 3 open.
C = [2 2 3; 2 2 4; 2 3 3; 2 3 4; 2 3 5; 2 3 6; 2 4 3; 2 4 4; 2 4 5; ...
     2 4 6; 2 4 7; 2 4 8; 3 2 4; 3 2 5; 3 2 6; 3 3 4; 3 3 5; 3 3 6; ...
     3 3 7; 3 3 8; 3 3 9];
cut = 12000; ns = 3000;
if quick, C = C([1 5 13 17],:); cut = 50; ns = 50; end
S = struct('N',{},'L',{},'p',{},'n',{},'exh',{},'P',{},'cls',{});
for c = 1:size(C,1)
    N = C(c,1); L = C(c,2); p = C(c,3); V = 2^L-1;
    W = double(dec2bin(1:V,L)=='1')';             % all nonzero columns
    if nchoosek(V+p-1,p) <= cut                   % multisets of columns
        I = nchoosek(1:V+p-1,p) - (0:p-1); exh = true;
    else
        rng(2e7+1e3*c,'twister'); I = randi(V,ns,p); exh = false;
    end
    n = size(I,1); Pt = rgs(p,N); P = false(n,1); cls = zeros(n,1);
    parfor m = 1:n
        M = W(:,I(m,:));                          %#ok<PFBNS>
        P(m) = th3cond(M,N,Pt,W);
        rng(2.5e7+1e3*c+m,'twister'); cls(m) = classify(randn(N,p),M);
    end
    S(c) = struct('N',N,'L',L,'p',p,'n',n,'exh',exh,'P',P,'cls',cls);
    fprintf('N=%d L=%d p=%2d n=%5d exh=%d | P %5d unique %5d not %5d open %5d | P&~U %d U&~P %d\n', ...
        N,L,p,n,exh,nnz(P),nnz(cls==1),nnz(cls==2),nnz(cls==3), ...
        nnz(P&cls~=1),nnz(~P&cls==1));
end
% Worked example: N=2, L=3, p=5 = NL-1 > N, L < p.
N = 2; L = 3; p = 5; W = double(dec2bin(1:7,L)=='1')'; Pt = rgs(p,N);
I = nchoosek(1:7+p-1,p) - (0:p-1); ex = [];
for m = 1:size(I,1)
    M = W(:,I(m,:));
    if numel(unique(I(m,:))) == p && all(any(M,2)) && th3cond(M,N,Pt,W)
        ex = M; break
    end
end
E = struct('M',ex);
if ~isempty(ex)
    % exhaustive check for one random (A,x): no other binary M' explains
    % the noise-free data K(M)x
    rng(31,'twister'); A = randn(N,p); x = randn(p,1);
    y = kr(A,ex)*x; d = inf(2^(L*p),1);
    for k = 0:2^(L*p)-1
        Mp = reshape(bitget(k,1:L*p),L,p);
        if isequal(Mp,ex), continue; end
        Q = orth(kr(A,Mp)); d(k+1) = norm(y-Q*(Q'*y))/norm(y);
    end
    E.A = A; E.x = x; E.dmin = min(d); E.nalt = 2^(L*p)-1;
    E.wit = witness(ex,N,Pt,W);
    fprintf('example M (columns are m_j):\n'); disp(ex)
    fprintf('smallest relative distance to range K(M''), M''~=M: %.3g over %d masks\n', ...
        E.dmin,E.nalt);
end
save(fullfile(out,'sharp.mat'),'S','E');
end

function ok = th3cond(M,N,Pt,W)
% Partition condition of Theorem 3 for every k and binary v ~in {0,m_k}.
[~,p] = size(M); ns = 2^p; ind = false(ns,1); ins = true(ns,size(W,2));
ind(1) = true; ins(1,:) = false;                  % empty class
for s = 1:ns-1
    J = bitget(s,1:p)==1; X = M(:,J);
    if rank(X) < nnz(J), continue; end
    ind(s+1) = true; Q = orth(X);
    ins(s+1,:) = vecnorm(W - Q*(Q'*W)) < 1e-9;    % v in span(M_J)
end
pw = 2.^(0:p-1); ok = true; val = false(size(Pt,1),1); B = zeros(size(Pt));
for r = 1:size(Pt,1)
    b = arrayfun(@(g) sum(pw(Pt(r,:)==g)),1:N);
    val(r) = all(ind(b+1)); B(r,:) = b(Pt(r,:));  % class of each element
end
if ~any(val), ok = false; return; end
for k = 1:p
    Sk = unique(B(val,k));
    cov = any(~ins(Sk+1,:),1);                    % some class avoids v
    cov(all(W == M(:,k),1)) = true;               % v = m_k is excluded
    if ~all(cov), ok = false; return; end
end
end

function w = witness(M,N,Pt,W)
% For every (k,v): index of one partition that satisfies (a) and (b).
p = size(M,2); w = zeros(p,size(W,2));
for k = 1:p
    for j = 1:size(W,2)
        v = W(:,j); if isequal(v,M(:,k)), continue; end
        for r = 1:size(Pt,1)
            g = Pt(r,:); okr = true;
            for c = 1:N
                J = g==c; X = M(:,J); if c == g(k), X = [X v]; end %#ok<AGROW>
                if rank(X) < size(X,2), okr = false; break; end
            end
            if okr, w(k,j) = r; break; end
        end
    end
end
end

function Pt = rgs(p,N)                            % set partitions, <= N classes
Pt = 1;
for i = 2:p
    Z = zeros(0,i);
    for r = 1:size(Pt,1)
        for g = 1:min(max(Pt(r,:))+1,N), Z(end+1,:) = [Pt(r,:) g]; end %#ok<AGROW>
    end
    Pt = Z;
end
end

%% ---------------------------------------------------------------------
function finite(out,quick)
% Gaussian A, independent Bernoulli(q) masks (not redrawn), rank tests.
Ns = [2 3]; qs = [0.3 0.5 0.7]; Ls = [4 6 8 10 12 14]; n = 200;
if quick, Ls = [4 6]; n = 5; end
[iN,iq,iL,io] = ndgrid(1:numel(Ns),1:numel(qs),1:numel(Ls),1:4);
G = [iN(:) iq(:) iL(:) io(:)]; nc = size(G,1); pp = zeros(nc,1);
for c = 1:nc
    N = Ns(G(c,1)); L = Ls(G(c,3)); o = [1 N 2*N 3*N]; pp(c) = N*L-o(G(c,4));
end
T = nc*n; cl = zeros(1,T); z = false(1,T);
parfor t = 1:T
    c = 1+floor((t-1)/n); N = Ns(G(c,1)); q = qs(G(c,2)); L = Ls(G(c,3)); %#ok<PFBNS>
    p = pp(c); rng(3e7+t,'twister');
    A = randn(N,p); M = double(rand(L,p) < q);
    cl(t) = classify(A,M); z(t) = all(any(M,1)) && size(unique(M','rows'),1) == p;
end
cls = reshape(cl,n,nc)'; nz = reshape(z,n,nc)';
save(fullfile(out,'finite.mat'),'Ns','qs','Ls','n','G','pp','cls','nz');
for c = 1:nc
    fprintf('N=%d q=%.1f L=%2d p=%2d | unique %.3f not %.3f open %.3f | nonzero distinct %.3f\n', ...
        Ns(G(c,1)),qs(G(c,2)),Ls(G(c,3)),pp(c),mean(cls(c,:)==1), ...
        mean(cls(c,:)==2),mean(cls(c,:)==3),mean(nz(c,:)));
end
end

%% ---------------------------------------------------------------------
function margin(out,quick,here)
% For the instances of E2 and E5: realized noise, cond(A), sigma_min(A)
% and the one-bit margin delta_1 = min over one-bit changes M' of
% dist(K(M)x, range K(M')) >= delta of Proposition 3. Outcome: whether the
% refitted true mask attains the certified BEB cost.
D = load(fullfile(here,'..','results_v4m','E2.mat')); Q = D.R(:); Sn = D.Sn;
n2 = numel(Q); if quick, n2 = 10; end
X2 = cell(n2,1);
parfor i = 1:n2
    s = ceil(i/20); seed = 8e6+1000*i; q = Q(i);  %#ok<PFBNS>
    assert(q.s == s,'E2 order');
    [A,B,M,x] = synth(Sn(s,2:end),seed);
    P = mbls.prep(A,B); vt = mbls.cost(P,M,mbls.solveX(P,M));
    assert(abs(vt-q.oracle) <= 1e-9*P.c0,'E2 instance %d not reproduced',i);
    X2{i} = feats(A,M,x,B-A*(M.*x')',q.cert==1,q.v(6),vt,P.c0,s,isequal(q.mk(6),1));
end
X2 = vertcat(X2{:});
F = fullfile(here,'..','results_v4m','E5.mat');
if ~exist(F,'file'), F = fullfile(here,'..','results_v4','E5.mat'); end
D = load(F); Z = D.R(:); snr = D.snr; Lv = D.Lv; ns = numel(snr); n = 30;
n5 = numel(Z); if quick, n5 = 10; end
X5 = cell(n5,1);
parfor i = 1:n5
    iL = ceil(i/(n*ns)); k = i-(iL-1)*n*ns; s = ceil(k/n); r = k-(s-1)*n; %#ok<PFBNS>
    z = Z(i); assert(z.iL == iL && z.s == s,'E5 order');
    L = Lv(iL); seed = 1.1e7+1000*(r+100*iL); rng(seed,'twister'); p = 6;
    sen = [0.2 0.2; 0.8 0.2; 0.2 0.8; 0.8 0.8]; src = rand(p,2);
    d2 = (sen(:,1)-src(:,1)').^2 + (sen(:,2)-src(:,2)').^2;
    A = 1./(0.2^2+d2); A = A./vecnorm(A);
    M = masks(L,p,0.5); x = 1+2*rand(p,1); Fm = A*(M.*x')';
    E = randn(4,L); sg = norm(Fm,'fro')/norm(E,'fro')*10^(-snr(s)/20);
    B = Fm + sg*E; P = mbls.prep(A,B);
    assert(abs(cond(A)-z.condA) <= 1e-8*z.condA,'E5 instance %d not reproduced',i);
    assert(abs(z.vt-mbls.cost(P,M,mbls.solveX(P,M))) <= 1e-9*P.c0,'E5 vt %d',i);
    X5{i} = feats(A,M,x,sg*E,z.cert==1,z.v,z.vt,P.c0,10+s,z.mk);
end
X5 = vertcat(X5{:});
save(fullfile(out,'margin.mat'),'X2','X5','snr','Lv');
for X = {X2,X5}
    Y = X{1}; c = [Y.cert]'; o = [Y.succ6]'; o4 = [Y.succ4]';
    fprintf('n %d, certified %d, true mask optimal (1e-6 rel) %d, (1e-4 rel) %d\n', ...
        numel(Y),nnz(c),nnz(c&o),nnz(c&o4));
    e = [Y.eta]'; fprintf('eta quantiles: %s\n',mat2str(prctl(e(c),[0 10 25 50 75 90 100]),3));
    fprintf('Prop.3-type condition ||E||_F < delta_1/2 met: %d\n',nnz(c & [Y.prop]'));
end
end

function f = feats(A,M,x,E,cert,v,vt,c0,s,mk)
[N,p] = size(A); L = size(M,1); K = kr(A,M); y = K*x;
d = inf;
for k = 1:p
    Km = K(:,[1:k-1 k+1:p]); Qm = orth(Km); r = y - Qm*(Qm'*y);
    Ek = kron(eye(L),A(:,k)); U = Ek - Qm*(Qm'*Ek);
    for l = 1:L
        w = M(:,k); w(l) = 1-w(l); u = U*w; uu = u'*u;
        if uu <= 1e-24*max(norm(Ek,'fro')^2,1), dk = norm(r);
        else, dk = sqrt(max(r'*r - (r'*u)^2/uu,0)); end
        d = min(d,dk);
    end
end
sh = norm(E,'fro')/sqrt(N*L); sv = svd(A); sk = svd(K);
f = struct('s',s,'cert',cert,'succ6',vt <= v+max(1e-6*v,1e-10*c0), ...
    'succ4',vt <= v+max(1e-4*v,1e-9*c0),'mk',mk,'delta',d,'Ef',norm(E,'fro'), ...
    'sh',sh,'eta',d/sh,'prop',norm(E,'fro') < d/2,'condA',sv(1)/sv(end), ...
    'sminA',sv(end)/sh,'sminK',sk(end)/sh,'cnorm',cond(A./vecnorm(A)));
end

%% ---------------------------------------------------------------------
function exact(out,quick)
% Decides the 'open' pairs of sharp.mat and finite.mat with the same A.
% By Theorem 1, with rank K(M) = p, (M,x) is identifiable for almost
% every x unless some M' ~= M has range K(M') = range K(M). This needs
% every column m'_k with m'_k kron a_k in range K(M) and rank K(M') = p,
% so it suffices to enumerate these candidate columns.
C = [2 2 3; 2 2 4; 2 3 3; 2 3 4; 2 3 5; 2 3 6; 2 4 3; 2 4 4; 2 4 5; ...
     2 4 6; 2 4 7; 2 4 8; 3 2 4; 3 2 5; 3 2 6; 3 3 4; 3 3 5; 3 3 6; ...
     3 3 7; 3 3 8; 3 3 9];
cut = 12000; ns = 3000;
if quick, C = C([1 5 13 17],:); cut = 50; ns = 50; end
D = load(fullfile(out,'sharp.mat')); S = D.S;
for c = 1:size(C,1)
    N = C(c,1); L = C(c,2); p = C(c,3); V = 2^L-1;
    W = double(dec2bin(1:V,L)=='1')';
    if nchoosek(V+p-1,p) <= cut, I = nchoosek(1:V+p-1,p) - (0:p-1);
    else, rng(2e7+1e3*c,'twister'); I = randi(V,ns,p); end
    ex = S(c).cls; io = find(ex == 3)'; bf = [0 0];
    for m = io
        M = W(:,I(m,:)); rng(2.5e7+1e3*c+m,'twister'); A = randn(N,p);
        ex(m) = decide(A,M);
        if L*p <= 12                                % brute-force cross-check
            x = randn(p,1); y = kr(A,M)*x; hit = false;
            for k = 0:2^(L*p)-1
                Mp = reshape(bitget(k,1:L*p),L,p); if isequal(Mp,M), continue; end
                Qp = orth(kr(A,Mp)); hit = hit || norm(y-Qp*(Qp'*y)) < 1e-9*norm(y);
            end
            bf = bf + [1, (ex(m)==1) == ~hit];
        end
    end
    if bf(1), fprintf('  brute-force check of open pairs: %d of %d agree\n',bf(2),bf(1)); end
    S(c).ex = ex;                                   % 1 identifiable, 2 not, 3 undecided
    fprintf('N=%d L=%d p=%2d n=%5d | identifiable %5d (P %5d) not %5d undecided %d | P&~id %d\n', ...
        N,L,p,numel(ex),nnz(ex==1),nnz(S(c).P),nnz(ex==2),nnz(ex==3),nnz(S(c).P & ex~=1));
end
save(fullfile(out,'sharp.mat'),'S','-append');
F = load(fullfile(out,'finite.mat')); ex = F.cls; [nc,n] = size(ex);
Ns = F.Ns; qs = F.qs; Ls = F.Ls; G = F.G; pp = F.pp;
for c = 1:nc
    for r = find(ex(c,:) == 3)
        t = (c-1)*n + r; N = Ns(G(c,1)); q = qs(G(c,2)); L = Ls(G(c,3)); p = pp(c);
        rng(3e7+t,'twister'); A = randn(N,p); M = double(rand(L,p) < q);
        ex(c,r) = decide(A,M);
    end
end
fprintf('finite: open %d -> identifiable %d, not %d, undecided %d\n', ...
    nnz(F.cls==3),nnz(F.cls==3 & ex==1),nnz(F.cls==3 & ex==2),nnz(ex==3));
save(fullfile(out,'finite.mat'),'ex','-append');
end

function k = decide(A,M)
[N,p] = size(A); L = size(M,1); A = A./vecnorm(A);
K = kr(A,M); Q = orth(K); W = double(dec2bin(1:2^L-1)=='1')'; Ck = cell(1,p);
for j = 1:p
    Y = reshape(A(:,j).*reshape(W,1,[]),N*L,[]); Y = Y./vecnorm(Y);
    Ck{j} = find(vecnorm(Y - Q*(Q'*Y)) < 1e-9);
end
nk = cellfun(@numel,Ck); k = 1;
if prod(nk) > 1e6, k = 3; return; end
id = ones(1,p);
for it = 1:prod(nk)
    Mp = zeros(L,p); for j = 1:p, Mp(:,j) = W(:,Ck{j}(id(j))); end
    if ~isequal(Mp,M)
        s = svd(kr(A,Mp));
        if s(end) >= 1e-9*s(1), k = 2; return; end
    end
    j = 1;                                          % next combination
    while j <= p && id(j) == nk(j), id(j) = 1; j = j+1; end
    if j <= p, id(j) = id(j)+1; end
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

function K = kr(A,M)
K = reshape(permute(A,[1 3 2]).*permute(M,[3 1 2]),[],size(A,2));
end

function y = prctl(x,p)                  % percentiles, linear interpolation
x = sort(x(:)); k = numel(x); y = zeros(size(p));
for i = 1:numel(p)
    r = 1 + (k-1)*p(i)/100; lo = floor(r);
    y(i) = x(lo) + (r-lo)*(x(min(lo+1,k))-x(lo));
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

function M = masks(L,p,q)               % no empty row or column
while true
    M = double(rand(L,p) < q);
    if all(any(M,1)) && all(any(M,2)), return; end
end
end
