clc; clear; close all;

%% --- DATA ---
data    = readmatrix('cube_clean.xlsx');
T_exp_C = data(:,2);
t_exp   = (0:length(T_exp_C)-1)';
T_exp   = T_exp_C + 273.15;
T_inf   = 25 + 273.15;
T_i     = T_exp(1);

%% --- GEOMETRY & SOLID PROPERTIES ---
L       = 0.04;
k_solid = 0.43;
rho     = 1607;
Cp      = 1100;
alpha   = k_solid / (rho * Cp);

%% --- AIR PROPERTIES ---
Tf      = (T_i + T_inf) / 2;
g       = 9.81;
beta    = 1 / Tf;
nu      = 1.5e-5;
Pr      = 0.7;
k_fluid = 0.026;

%% --- RAYLEIGH NUMBERS (separate Lc per surface) ---
% Vertical faces: Lc = L (full side height)
Ra_v  = g * beta * (T_i - T_inf) * L^3 / nu^2 * Pr;

% Top/bottom faces: Lc = As/p = L^2 / (4L) = L/4
Lc_h  = L / 4;
Ra_h  = g * beta * (T_i - T_inf) * Lc_h^3 / nu^2 * Pr;

%% --- NUSSELT NUMBERS ---
Nu_v   = (0.825 + (0.387 * Ra_v^(1/6)) / (1 + (0.492/Pr)^(9/16))^(8/27))^2;
Nu_top = 0.54 * Ra_h^(1/4);
Nu_bot = 0.27 * Ra_h^(1/4);

%% --- HEAT TRANSFER COEFFICIENTS ---
h_v   = Nu_v   * k_fluid / L;
h_top = Nu_top * k_fluid / Lc_h;
h_bot = Nu_bot * k_fluid / Lc_h;

% Area-weighted average: 4 vertical + 1 top + 1 bottom
h = (4*h_v + h_top + h_bot) / 6;

%% --- BIOT NUMBER (half-length = L/2) ---
Bi = h * (L/2) / k_solid;

fprintf('Ra_v    = %.4e\n', Ra_v);
fprintf('Ra_h    = %.4e\n', Ra_h);
fprintf('Nu_v    = %.4f\n', Nu_v);
fprintf('Nu_top  = %.4f\n', Nu_top);
fprintf('Nu_bot  = %.4f\n', Nu_bot);
fprintf('h_v     = %.4f W/(m2.K)\n', h_v);
fprintf('h_top   = %.4f W/(m2.K)\n', h_top);
fprintf('h_bot   = %.4f W/(m2.K)\n', h_bot);
fprintf('h_avg   = %.4f W/(m2.K)\n', h);
fprintf('Bi      = %.6f\n\n', Bi);

%% --- EIGENVALUE (First Root): lambda * tan(lambda) = Bi ---
fun     = @(lam) lam .* tan(lam) - Bi;
% The first root for an infinite plane wall is always between 0 and pi/2
lambda1 = fzero(fun, 1.0); 

%% --- COEFFICIENT (1st term) ---
A1 = (4 * sin(lambda1)) / (2*lambda1 + sin(2*lambda1));

fprintf('lambda1 = %.6f\n', lambda1);
fprintf('A1      = %.6f\n', A1);
fprintf('theta(0)= %.6f\n', A1^3); % (A1 * A1 * A1 for a cube)

%% --- FOURIER NUMBER & SLAB SERIES (1-Term) ---
Fo         = alpha * t_exp / (L/2)^2;
theta_slab = A1 * exp(-lambda1^2 * Fo);

%% --- CUBE PRODUCT SOLUTION ---
% A cube is the intersection of 3 mutually perpendicular infinite plane walls
theta_th = theta_slab .^ 3;

%% --- BACK TO TEMPERATURE ---
T_th      = T_inf + theta_th * (T_i - T_inf);
theta_exp = (T_exp - T_inf) ./ (T_i - T_inf);

%% --- PLOTS ---
figure;
plot(t_exp, T_exp_C,       'ro', 'MarkerSize', 3, 'DisplayName', 'Experimental'); hold on;
plot(t_exp, T_th - 273.15, 'b-', 'LineWidth',  2, 'DisplayName', 'Theoretical (1-term)');
xlabel('Time (s)'); ylabel('Temperature (°C)');
title('Cube — Centre Temperature (1-term)');
legend; grid on;

figure;
plot(t_exp, theta_exp, 'ro', 'MarkerSize', 3, 'DisplayName', '\theta_{exp}'); hold on;
plot(t_exp, theta_th,  'b-', 'LineWidth',  2, 'DisplayName', '\theta_{theory} (1-term)');
xlabel('Time (s)'); ylabel('\theta');
title('\theta vs Time (Cube 3D product, 1-term)');
legend; grid on;