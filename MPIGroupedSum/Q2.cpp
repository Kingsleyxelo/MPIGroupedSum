#include <mpi.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <cstdlib>

using namespace std;

int main(int argc, char** argv) {

    MPI_Init(&argc, &argv);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Must have exactly 15 processes
    if (world_size != 15) {
        if (world_rank == 0) {
            cout << "Error: Requires exactly 15 processes (5 groups x 3 processes)." << endl;
        }
        MPI_Finalize();
        return 1;
    }

    // CREATE GROUPS 
    int color = world_rank / 3;
    int key = world_rank % 3;

    MPI_Comm group_comm;
    MPI_Comm_split(MPI_COMM_WORLD, color, key, &group_comm);

    int local_rank;
    MPI_Comm_rank(group_comm, &local_rank);

    bool is_group_root = (local_rank == 0);

    // GLOBAL ROOT READS FILE 
    vector<int> all_data;
    int total_numbers = 0;

    if (world_rank == 0) {
        ifstream file("C:/Users/Kingsley/source/repos/MPIGroupedSum/x64/Debug/numbers.txt");
        int value;

        if (!file) {
            cout << "Error: Could not open file." << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        while (file >> value) {
            all_data.push_back(value);
        }

        total_numbers = all_data.size();

        cout << "Root read " << total_numbers << " numbers." << endl;
    }

    // DISTRIBUTE TO GROUP ROOTS
    vector<int> my_portion;
    int my_size = 0;

    if (world_rank == 0) {

        int base = total_numbers / 5;
        int rem = total_numbers % 5;
        int start = 0;

        for (int g = 0; g < 5; g++) {

            int size_g = base + (g < rem ? 1 : 0);

            if (g == 0) {
                my_portion.assign(all_data.begin(), all_data.begin() + size_g);
                my_size = size_g;
            }
            else {
                MPI_Send(&size_g, 1, MPI_INT, g * 3, 0, MPI_COMM_WORLD);
                MPI_Send(all_data.data() + start, size_g, MPI_INT, g * 3, 1, MPI_COMM_WORLD);
            }

            start += size_g;
        }

    }
    else if (is_group_root) {

        MPI_Recv(&my_size, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (my_size > 0) {
            my_portion.resize(my_size);
            MPI_Recv(my_portion.data(), my_size, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // DISTRIBUTE INSIDE GROUP 
    vector<int> local_data;
    int local_size = 0;

    if (is_group_root) {

        int base = my_size / 3;
        int rem = my_size % 3;
        int start = 0;

        for (int i = 0; i < 3; i++) {

            int sz = base + (i < rem ? 1 : 0);

            if (i == 0) {
                local_data.assign(my_portion.begin(), my_portion.begin() + sz);
                local_size = sz;
            }
            else {
                MPI_Send(&sz, 1, MPI_INT, i, 10, group_comm);
                MPI_Send(my_portion.data() + start, sz, MPI_INT, i, 11, group_comm);
            }

            start += sz;
        }

    }
    else {

        MPI_Recv(&local_size, 1, MPI_INT, 0, 10, group_comm, MPI_STATUS_IGNORE);

        if (local_size > 0) {
            local_data.resize(local_size);
            MPI_Recv(local_data.data(), local_size, MPI_INT, 0, 11, group_comm, MPI_STATUS_IGNORE);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // LOCAL COMPUTATION 
    long long local_sum = 0;

    for (int i = 0; i < local_size; i++) {
        local_sum += local_data[i];
    }

    // GROUP REDUCTION 
    long long group_sum = 0;

    MPI_Reduce(&local_sum, &group_sum, 1,
        MPI_LONG_LONG_INT, MPI_SUM,
        0, group_comm);

    // SEND TO GLOBAL ROOT 
    if (is_group_root && world_rank != 0) {
        MPI_Send(&group_sum, 1, MPI_LONG_LONG_INT, 0, 20, MPI_COMM_WORLD);
    }

    // FINAL SUM
    if (world_rank == 0) {

        long long total_sum = group_sum;
        long long temp;

        for (int g = 1; g < 5; g++) {
            MPI_Recv(&temp, 1, MPI_LONG_LONG_INT, g * 3,
                20, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            total_sum += temp;
        }

        cout << "\nFINAL SUM = " << total_sum << endl;
    }

    MPI_Comm_free(&group_comm);
    MPI_Finalize();

    return 0;
}