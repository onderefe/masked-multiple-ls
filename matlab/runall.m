function o = runall(A,B,Mt,xt,opt,seed)
% RUNALL  Run every method on one instance and collect the metrics.
%   opt.meta / opt.milp : run the metaheuristics / the MILP on this instance
%   opt.tb, opt.tm, opt.tp : time limits of BEB, MILP, PSO and GA-MI [s]
%   opt.nGen : generations of the hybrid GA
% The true (Mt,xt) is used only for evaluation and, through the refitted
% cost o.oracle, as one candidate of the reference value. It is never
% given to a method.
% Every final mask is refitted by least squares (this favours the
% metaheuristics, which otherwise return an unpolished x).
% Method order: see runall_names.m
nm = numel(runall_names()); U = 5;
[v,mk,hm,ex,es,tm] = deal(nan(1,nm));
tic; P = mbls.prep(A,B); tp = toc; F = A*(Mt.*xt(:)')';
rng(seed+1,'twister'); r0 = -U+2*U*rand(P.p,1);

t = tic; M = mbls.bestM(P,mbls.lsr(P));                    rec(1,M,tp+toc(t));
t = tic; M = mbls.als(P,r0);                               rec(2,M,tp+toc(t));
t = tic; M = mbls.alsMulti(P,50,U);                        rec(3,M,tp+toc(t));
t = tic; [M,x,J] = mbls.als(P,mbls.lsr(P)); t4 = tp+toc(t); rec(4,M,t4);
t = tic; [M5,~,J5] = mbls.flip(P,M,x,J);    t5 = t4+toc(t); rec(5,M5,t5);
b = mbls.bnb(P,M5,J5,opt.tb);                              rec(6,b.M,t5+b.time);
o.cert = b.cert; o.nodes = b.nodes; o.gap = (v(6)-min(b.lb,v(6)))/max(v(6),eps);
[o.mcert,o.mgap,o.mlb] = deal(nan);
if opt.milp
    q = mbls.milp(P,M5,J5,U,opt.tm);                       rec(7,q.M,t5+q.time);
    o.mcert = double(q.cert); o.mlb = q.lb;
    o.mgap = (q.v-min(q.lb,q.v))/max(q.v,eps);
end
if opt.meta
    par = struct('nGen',opt.nGen,'nPop',150,'lim',U,'mub',0.2,'muc',0.1, ...
                 'sig',0.1,'gam',0.1);
    ver = {'orijinal','duzeltilmis'};       % original / re-evaluated version
    for k = 1:2
        rng(seed+1+k,'twister'); par.surum = ver{k};
        t = tic; g = ga_hizli(A,B,par);                    rec(7+k,g.M,toc(t));
    end
    rng(seed+4,'twister'); t = tic; M = mbls.pso(P,U,opt.tp);  rec(10,M,toc(t));
    rng(seed+5,'twister'); t = tic; M = mbls.gami(P,U,opt.tp); rec(11,M,toc(t));
end
o.oracle = mbls.cost(P,Mt,mbls.solveX(P,Mt));
if o.cert, o.ref = v(6); else, o.ref = min([v o.oracle]); end
o.c0 = P.c0; o.xmax = max(abs(mbls.solveX(P,b.M)));
o.v = v; o.mk = mk; o.hm = hm; o.ex = ex; o.es = es; o.tm = tm;
o.opt = double(v - o.ref <= max(1e-4*o.ref,1e-9*P.c0)); o.opt(isnan(v)) = nan;

    function rec(i,M,time)
        x = mbls.solveX(P,M);
        v(i) = mbls.cost(P,M,x); tm(i) = time;
        mk(i) = isequal(M,Mt); hm(i) = mean(M(:)==Mt(:));
        ex(i) = sqrt(mean((x(:)-xt(:)).^2));               % coefficient RMSE
        es(i) = mean((A*(M.*x(:)')' - F).^2,'all');        % MSE to clean signal
    end
end
