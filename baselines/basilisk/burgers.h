/**
Benchmark v1 Burgers baseline on an adaptive quadtree/octree (Basilisk).

  u_t + div(u^2/2 * (1,...,1)) = nu Lap u,   unit box, u = 0 on the walls, T = 0.25

Second-order central-upwind finite volumes (conservation.h, minmod slopes) for the
flux, implicit multigrid diffusion (diffusion.h), wavelet-estimate adaptation of u
every step. Included by burgers2d.c (quadtree) and burgers3d.c (octree).

Arguments: nu maxlevel minlevel tol uniform outdir background ngauss
           then per Gaussian: amplitude cx cy cz s1 s2 s3_or_angle
  2D: s1 = sigma_t, s2 = sigma_n, last = tangent angle in degrees (cz ignored)
  3D: s1,s2,s3 = axis sigmas
Output: leaves_K.bin per saved time K = 0..5 (t = 0.05 K): doubles x y [z] Delta u per leaf;
        stats.txt with solver seconds (output excluded), steps and cell counts.
*/
#include "conservation.h"
#include "diffusion.h"
#include <time.h>

scalar u[];
scalar * scalars = {u};
vector * vectors = NULL;

double NU = 1e-3, TOL = 1e-3, BG = 0.15;
int MAXLEVEL = 9, MINLEVEL = 4, UNIFORM = 0, NG = 0;
double G[8][7];
char OUTDIR[1024] = ".";
double t_out = 0., t_start = 0.;
long cell_steps = 0, nsteps = 0, maxcells = 0;

static double now() {
  struct timespec ts; clock_gettime (CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9*ts.tv_nsec;
}

void flux (const double * s, double * f, double * e) {
  f[0] = sq(s[0])/2.;
  e[0] = e[1] = s[0];
}

double u0 (double x, double y, double z) {
  double v = BG;
  for (int g = 0; g < NG; g++) {
#if dimension == 3
    v += G[g][0]*exp(-.5*(sq((x - G[g][1])/G[g][4]) + sq((y - G[g][2])/G[g][5]) + sq((z - G[g][3])/G[g][6])));
#else
    double a = G[g][6]*pi/180., dx = x - G[g][1], dy = y - G[g][2];
    double tt = cos(a)*dx + sin(a)*dy, nn = -sin(a)*dx + cos(a)*dy;
    v += G[g][0]*exp(-.5*(sq(tt/G[g][4]) + sq(nn/G[g][5])));
#endif
  }
  double env = sq(sin(pi*x))*sq(sin(pi*y));
#if dimension == 3
  env *= sq(sin(pi*z));
#endif
  return env*v;
}

u[left] = dirichlet(0.);
u[right] = dirichlet(0.);
u[top] = dirichlet(0.);
u[bottom] = dirichlet(0.);
#if dimension == 3
u[front] = dirichlet(0.);
u[back] = dirichlet(0.);
#endif

int main (int argc, char * argv[]) {
  if (argc < 9) { fprintf (stderr, "usage: see header\n"); return 1; }
  NU = atof(argv[1]); MAXLEVEL = atoi(argv[2]); MINLEVEL = atoi(argv[3]); TOL = atof(argv[4]);
  UNIFORM = atoi(argv[5]); strncpy (OUTDIR, argv[6], 1000); BG = atof(argv[7]); NG = atoi(argv[8]);
  for (int g = 0; g < NG; g++)
    for (int k = 0; k < 7; k++)
      G[g][k] = atof(argv[9 + 7*g + k]);
  N = 1 << (UNIFORM ? MAXLEVEL : MINLEVEL);
  t_start = now();
  run();
}

event init (i = 0) {
  if (!UNIFORM) {
    astats s; int k = 0;
    do {
      foreach() u[] = u0 (x, y, z);
      s = adapt_wavelet ({u}, (double[]){TOL}, MAXLEVEL, MINLEVEL);
    } while ((s.nf || s.nc) && k++ < 30);
  }
  foreach() u[] = u0 (x, y, z);
}

event diffuse (i++) {
  if (dt > 0. && NU > 0.) {
    face vector D[];
    foreach_face() D.x[] = NU;
    diffusion (u, dt, D);
  }
}

event adapt (i++) {
  if (!UNIFORM)
    adapt_wavelet ({u}, (double[]){TOL}, MAXLEVEL, MINLEVEL);
  long n = 0;
  foreach(reduction(+:n)) n++;
  cell_steps += n; nsteps++;
  if (n > maxcells) maxcells = n;
}

event output (t = 0.; t <= 0.25; t += 0.05) {
  double t0 = now();
  char name[1200]; sprintf (name, "%s/leaves_%d.bin", OUTDIR, (int) round (t/0.05));
  FILE * fp = fopen (name, "wb");
  foreach(serial) {
#if dimension == 3
    double row[5] = {x, y, z, Delta, u[]};
    fwrite (row, sizeof(double), 5, fp);
#else
    double row[4] = {x, y, Delta, u[]};
    fwrite (row, sizeof(double), 4, fp);
#endif
  }
  fclose (fp);
  t_out += now() - t0;
}

event finish (t = 0.25, last) {
  char name[1200]; sprintf (name, "%s/stats.txt", OUTDIR);
  FILE * fp = fopen (name, "w");
  fprintf (fp, "solver_seconds %.6f\nsteps %ld\nmean_cells %.3f\nmax_cells %ld\noutput_seconds %.6f\n",
	   now() - t_start - t_out, nsteps, cell_steps/(double) nsteps, maxcells, t_out);
  fclose (fp);
}
