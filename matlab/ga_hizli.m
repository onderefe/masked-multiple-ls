function out = ga_hizli(A, B, par)
% GA_HIZLI  Vectorized equivalent of the original two-stage hybrid GA
% (RunGA2.m of the earlier study), in two versions ("hizli" = fast).
%   par.surum = 'orijinal' (original, HGA): behaves EXACTLY like RunGA2,
%       stale costs included:
%       - initial x = 0; the continuous population is first evaluated with
%         the all-ones mask
%       - costs of existing individuals are not recomputed when x*/m* change
%       - offspring enter the merge twice; bound clipping AFTER the cost
%   par.surum = 'duzeltilmis' (corrected, HGA-R): initial x* random and in
%       the population; at the start of each branch the population is
%       re-evaluated with the current x*/m*; offspring are added once;
%       clipping BEFORE the cost (600 evaluations per generation, 300 in
%       the original)
%   par.nGen, par.nPop, par.lim (|x|<=lim), par.mub, par.muc, par.sig, par.gam
% Cost: J = (1/N)*sum_l ||b_l - A(m_l.*x)||^2 (same definition as RunGA2).
% The random-number SEQUENCE differs from RunGA2; the equivalence is in
% distribution. No toolbox is needed.
[N,p] = size(A); L = size(B,2); nV = L*p; nP = par.nPop;
G = A'*A/N; H = A'*B/N; c0 = sum(B.^2,'all')/N;      % H: p x L
orj = strcmp(par.surum,'orijinal');
nC = round(nP/2)*2; h2 = nC/2;

Pb = randi([0 1], nP, nV);
Pc = -par.lim + 2*par.lim*rand(nP,p);
if orj
    xs = zeros(1,p);
    Cc = costC(Pc, ones(1,nV));
else
    xs = Pc(nP,:);                                    % x*[0] in the population
    Cc = [];
end
% Optional (v5): par.M0, par.x0 = warm start (only 'duzeltilmis');
% par.tmax = time limit [s]. Without these fields the behavior is unchanged.
t0 = tic; tmax = inf; if isfield(par,'tmax'), tmax = par.tmax; end
if ~orj && isfield(par,'M0')
    Pb(1,:) = reshape(par.M0',1,[]);
    Pc(nP,:) = min(max(par.x0(:)',-par.lim),par.lim); xs = Pc(nP,:);
end
Cb = costB(Pb, xs);
[bCb,i] = min(Cb); bPb = Pb(i,:);                     % first minimum (strict <)
if orj, [bCc,i] = min(Cc); bPc = Pc(i,:); end
hist = nan(par.nGen,1); nEval = 2*nP;

for g = 1:par.nGen
    if toc(t0) > tmax, break; end
    % ---- binary branch ----
    if ~orj, Cb = costB(Pb, xs); nEval = nEval + nP; end
    i1 = rulet(Cb,h2); i2 = rulet(Cb,h2);
    al = maske(h2,nV);
    Q1 = al.*Pb(i1,:) + (1-al).*Pb(i2,:);
    Q2 = (1-al).*Pb(i1,:) + al.*Pb(i2,:);
    Q = [Q1;Q2]; f = rand(nC,nV) < par.mub; Q(f) = 1-Q(f);
    Cq = costB(Q, xs); nEval = nEval + nC;
    if orj
        [v,i] = min(Cq); if v < bCb, bCb = v; bPb = Q(i,:); end
        Pb = [Pb;Q;Q]; Cb = [Cb;Cq;Cq];
    else
        Pb = [Pb;Q];   Cb = [Cb;Cq];
    end
    [Cb,s] = sort(Cb); Cb = Cb(1:nP); Pb = Pb(s(1:nP),:);
    if ~orj, bCb = Cb(1); bPb = Pb(1,:); end

    % ---- continuous branch ----
    if ~orj, Cc = costC(Pc, bPb); nEval = nEval + nP; end
    i1 = rulet(Cc,h2); i2 = rulet(Cc,h2);
    al = -par.gam + (1+2*par.gam)*rand(h2,p);
    Q = [al.*Pc(i1,:)+(1-al).*Pc(i2,:); (1-al).*Pc(i1,:)+al.*Pc(i2,:)];
    f = rand(nC,p) < par.muc; r = randn(nC,p); Q(f) = Q(f) + par.sig*r(f);
    if ~orj, Q = min(max(Q,-par.lim),par.lim); end
    Cq = costC(Q, bPb); nEval = nEval + nC;
    if orj
        Q = min(max(Q,-par.lim),par.lim);
        [v,i] = min(Cq); if v < bCc, bCc = v; bPc = Q(i,:); end
        Pc = [Pc;Q;Q]; Cc = [Cc;Cq;Cq];
    else
        Pc = [Pc;Q];   Cc = [Cc;Cq];
    end
    [Cc,s] = sort(Cc); Cc = Cc(1:nP); Pc = Pc(s(1:nP),:);
    if ~orj, bCc = Cc(1); bPc = Pc(1,:); end
    xs = bPc;
    if orj, hist(g) = bCb; else, hist(g) = bCc; end
    if hist(g) <= 0, break; end
end
out.M = reshape(bPb,p,L)'; out.x = xs(:); out.hist = hist;
out.Jkayit = bCb; out.JcKayit = bCc; out.nEval = nEval;
out.Jgercek = costB(bPb, xs);            % true cost of the final pair

    function c = costB(P, x)             % P: n x nV (blocks of length p per dataset)
        n = size(P,1);
        Z = reshape(P',p,[])'.*x;                     % (n*L) x p, dataset index inner
        Hr = repmat(H',n,1);
        e = sum((Z*G).*Z,2) - 2*sum(Z.*Hr,2);
        c = c0 + sum(reshape(e,L,n),1)';
    end
    function c = costC(X, mv)            % X: n x p, mv: 1 x nV
        Mm = reshape(mv,p,L)';
        Qm = G.*(Mm'*Mm); hm = sum(Mm'.*H,2);
        c = c0 + sum((X*Qm).*X,2) - 2*X*hm;
    end
end

function idx = rulet(C,n)
    av = mean(C); if av ~= 0, C = C/av; end
    cs = cumsum(exp(-C));
    idx = min(sum(rand(n,1)*cs(end) > cs', 2) + 1, numel(C));
end

function al = maske(n,nV)                % one-point / two-point / uniform crossover
    k = randi(3,n,1); pos = 1:nV;
    j = randi(nV-1,n,1);
    a = randi(nV,n,1); b = randi(nV-1,n,1); b = b + (b>=a);
    j1 = min(a,b); j2 = max(a,b);
    al = (k==1).*(pos<=j) + (k==2).*(pos<=j1 | pos>j2) + ...
         (k==3).*randi([0 1],n,nV);
end
