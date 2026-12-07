function T = validate_v4(n)
% VALIDATE_V4  BEB (v4 bound) against exhaustive search on small instances,
% including p > N, strongly correlated regressors and near-zero noise.
% Ridge scales rs = 1e-14, 1e-12, 1e-10 and the pseudoinverse (rs = 0),
% each from a poor ALS start and without an incumbent (cold start).
% Deviations (BEB cost - exhaustive optimum) are divided by the certificate
% tolerance max(1e-6*J*, 1e-10*c0); values <= 1 agree with the certificate.
% No toolbox is needed. Output: table T, also saved to ../results_v4.
if nargin < 1, n = 20; end
here = fileparts(mfilename('fullpath')); addpath(here);
out = fullfile(here,'..','results_v4'); if ~exist(out,'dir'), mkdir(out); end
D = [2 3 3; 3 3 4; 5 3 4; 2 4 3; 3 4 3; 6 4 3; 2 5 2; 3 5 2];   % N p L
rho = [0 0.98]; a = [0.3 1e-4];                     % correlation, noise
RS = [1e-14 1e-12 1e-10 0]; nr = numel(RS);
rows = {};
for c = 1:size(D,1)
  for ir = 1:2
    for ia = 1:2
      N = D(c,1); p = D(c,2); L = D(c,3);
      e = nan(n,4*nr+2);
      for i = 1:n
        rng(1e5*c+1e4*ir+1e3*ia+i,'twister');
        A = randn(N,p)*chol((1-rho(ir))*eye(p)+rho(ir)*ones(p));
        M = double(rand(L,p)<0.5); x = (1+2*rand(p,1)).*sign(randn(p,1));
        B = A*(M.*x')' + a(ia)*(2*rand(N,L)-1); P = mbls.prep(A,B);
        best = inf;
        for s = 0:2^(L*p)-1
          Ms = reshape(bitget(s,1:L*p),L,p);
          best = min(best, mbls.cost(P,Ms,mbls.solveX(P,Ms)));
        end
        [M0,~,v0] = mbls.als(P,randn(p,1));
        sc = max(1e-6*abs(best),1e-10*P.c0);   % certificate tolerance at the optimum
        for k = 1:nr
          b = mbls.bnb(P,M0,v0,60,RS(k));
          z = mbls.bnb(P,[],inf,60,RS(k));
          e(i,4*k-3:4*k) = [b.cert, (b.v-best)/sc, z.cert, (z.v-best)/sc];
        end
        e(i,end-1) = cond(A); e(i,end) = best/P.c0;
      end
      r = {N,p,L,rho(ir),a(ia),n};
      for k = 1:nr
        r = [r {sum(e(:,4*k-3)), max(e(:,4*k-2)), sum(e(:,4*k-1)), max(e(:,4*k))}]; %#ok<AGROW>
      end
      rows(end+1,:) = [r {max(e(:,end-1)), min(e(:,end))}]; %#ok<AGROW>
    end
  end
end
nm = {'N','p','L','rho','a','n'};
for k = 1:nr
  t = sprintf('r%g',RS(k)); t = strrep(strrep(t,'-','m'),'.','p');
  nm = [nm strcat(t,{'_cert','_dev','_certCold','_devCold'})]; %#ok<AGROW>
end
T = cell2table(rows,'VariableNames',[nm {'maxCondA','minJoverC0'}]);
save(fullfile(out,'validate_v4.mat'),'T');
writetable(T,fullfile(out,'validate_v4.csv'));
disp(T)
end
